"""Small population forecasting run with final-epoch held-out diagnostics."""
from pathlib import Path
import math
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.experiments.forecasting.data import load_recordings, recording_identity
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll
from src.training.contrastive import NuCLRLoss, _gather_rows
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


def run(cfg, evaluate=True):
    require_compute()
    if min(cfg.epochs, cfg.batch_size, cfg.cpu_threads) < 1 or cfg.forecast_weight <= 0:
        raise ValueError('Epochs, batch size, threads, and forecast weight must be positive')
    geometry = cfg.get('geometry')
    if geometry:
        if (cfg.batch_size < 3 or not 0 <= geometry.warmup_epochs < cfg.epochs
                or geometry.chunk_size < 1 or not math.isfinite(geometry.weight) or geometry.weight <= 0
                or not math.isfinite(geometry.margin) or geometry.margin <= 0
                or not math.isfinite(geometry.min_harm_gap) or geometry.min_harm_gap < 0):
            raise ValueError('Invalid functional-geometry configuration')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    records, inventory = load_recordings(cfg)
    inventory.to_csv(output / 'recordings.csv', index=False)
    for key, data in records.items():
        directory = output / 'recordings' / key
        directory.mkdir(parents=True)
        data.units.to_csv(directory / 'units.csv', index=False)
        data.trials.to_csv(directory / 'trial_audit.csv', index=False)
        data.partitions.to_csv(directory / 'partitions.csv', index=False)
    recording_sources = recording_identity(records)
    if cfg.get('cohort_reference_checkpoint'):
        reference = torch.load(cfg.cohort_reference_checkpoint, map_location='cpu', weights_only=False)
        if recording_sources != reference['recordings']:
            raise ValueError('Session identities or selected unit rows differ from the reference run')
        del reference
    model = PopulationForecastNuCLR(**OmegaConf.to_container(cfg.model)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                  weight_decay=cfg.optimizer.weight_decay)
    criterion = NuCLRLoss(**OmegaConf.to_container(cfg.loss))
    print(f'{len(records)} recordings; {sum(len(d.units) for d in records.values())} units; '
          f'context={cfg.model.time_bins * cfg.bin_size_s:g}s; '
          f'forecast={cfg.model.forecast_bins * cfg.bin_size_s:g}s', flush=True)
    rows = []
    geometry_gradient = None
    started = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        rng = np.random.default_rng(cfg.seed + epoch)
        schedule, pair_count = [], 0
        for key, data in records.items():
            pairs = data.training_pairs(rng)
            if not pairs:
                raise ValueError(f'No training pairs for {key}')
            pair_count += len(pairs)
            schedule.extend((key, pairs[start:start + cfg.batch_size])
                            for start in range(0, len(pairs), cfg.batch_size))
        rng.shuffle(schedule)
        totals = np.zeros(5)
        steps, total_weight = 0, 0
        geometry_total, ranking_credit, triplets_total = 0., 0., 0
        geometry_active = bool(geometry and epoch > geometry.warmup_epochs)
        for key, pairs in schedule:
            batch = records[key].batch(pairs, rng, device)
            optimizer.zero_grad(set_to_none=True)
            first = model(batch['window_a'], batch['unit_mask_a'])
            second = model(batch['window_b'], batch['unit_mask_b'])
            contrastive, metrics = criterion(first, second, batch)
            identity = _gather_rows(first.projection, batch['anchor_rows_a'])
            state = second.population_state[:, None].expand(-1, identity.shape[1], -1)
            rates = model.forecaster(identity, state)
            valid = batch['anchor_mask'][..., None].expand_as(rates)
            forecast = poisson_nll(rates, batch['future']).masked_select(valid).mean()
            loss = contrastive + cfg.forecast_weight * forecast
            if geometry_active:
                # Keep each query's earlier one-second neuron identity and future
                # fixed; only substitute the current population state.
                harm = symmetric_swap_harm(model.forecaster, identity, second.population_state,
                                           batch['future'], batch['anchor_mask'], geometry.chunk_size)
                geometry_loss, stats = swap_ranking_loss(second.population_state, harm,
                                                        geometry.margin, geometry.min_harm_gap)
                loss = loss + geometry.weight * geometry_loss
                triplets = stats['geometry_triplets']
                geometry_total += geometry_loss.item() * triplets
                ranking_credit += stats['geometry_ranking_accuracy'] * triplets
                triplets_total += triplets
                if geometry_gradient is None and triplets:
                    gradient = torch.autograd.grad(geometry_loss, model.forecaster.state_encoder[1].weight,
                                                   retain_graph=True)[0]
                    norm = gradient.norm().item()
                    if math.isfinite(norm) and norm > 0:
                        geometry_gradient = dict(epoch=epoch, norm=norm, triplets=triplets)
                        print(f'Geometry gradient reaches population-state encoder: {norm:.6g}', flush=True)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip,
                                          error_if_nonfinite=True)
            optimizer.step()
            weight = metrics['_weight']
            totals += np.array([loss.item(), contrastive.item(), forecast.item(),
                                metrics['retrieval_accuracy'], metrics['retrieval_chance']]) * weight
            steps += 1
            total_weight += weight
        values = totals / total_weight
        row = dict(epoch=epoch, pairs=pair_count, steps=steps, total_loss=values[0],
                   contrastive_loss=values[1], forecast_nll=values[2],
                   retrieval_accuracy=values[3], retrieval_chance=values[4],
                   elapsed_s=time.monotonic() - started)
        if geometry:
            row.update(geometry_active=geometry_active,
                       geometry_loss=geometry_total / max(triplets_total, 1),
                       geometry_ranking_accuracy=ranking_credit / triplets_total if triplets_total else np.nan,
                       geometry_triplets=triplets_total)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / 'training.csv', index=False)
        saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     config=OmegaConf.to_container(cfg, resolve=True),
                     recordings=recording_sources)
        if geometry:
            saved['geometry_gradient'] = geometry_gradient
        temporary = output / 'checkpoint.tmp'
        torch.save(saved, temporary)
        temporary.replace(output / 'checkpoint.pt')
        print(f'Epoch {epoch:2d}/{cfg.epochs}: forecast NLL={values[2]:.4f}; '
              f'retrieval={values[3]:.1%} (chance {values[4]:.1%}); '
              f'{steps} steps; elapsed {row["elapsed_s"]:.0f}s', flush=True)
        if geometry_active:
            print(f'  geometry={row["geometry_loss"]:.5f}; ranking={row["geometry_ranking_accuracy"]:.3f}; '
                  f'{triplets_total:,} ordered triplets', flush=True)
    if geometry and geometry_gradient is None:
        raise RuntimeError('Geometry training completed without a nonzero state-encoder gradient')
    if evaluate:
        from src.experiments.forecasting.cohort import evaluate_cohort
        evaluate_cohort(cfg, records, model, output)
    return output
