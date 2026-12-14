"""Existing population forecast and swap geometry, with fixed pretrained identities."""
import hashlib
import math
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss
from src.experiments.forecasting.fixed_identity_data import load_records, window_starts, make_batch


def run(cfg):
    require_compute()
    if min(cfg.epochs, cfg.batch_size, cfg.cpu_threads) < 1 or cfg.batch_size < 3:
        raise ValueError('Positive epochs/threads and batch size >=3 required')
    if not 0 < cfg.split.train_fraction < cfg.split.train_fraction + cfg.split.probe_fraction < 1:
        raise ValueError('Need positive train/probe/test fractions')
    if cfg.split.gap_s < (cfg.model.time_bins + cfg.model.forecast_bins) * cfg.bin_size_s:
        raise ValueError('Partition gap must cover one context plus forecast')
    if not 0 < cfg.sampling.min_unit_fraction <= 1 or cfg.model.dim != 128:
        raise ValueError('Invalid population sampling or fixed identity width')
    if not 0 <= cfg.geometry.warmup_epochs < cfg.epochs or min(cfg.geometry.weight, cfg.geometry.margin) <= 0:
        raise ValueError('Geometry must be active during training')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    OmegaConf.save(cfg, output / 'config.yaml')
    records = load_records(cfg, output)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(cfg.model)).to(cfg.device)
    # This head only served the former contrastive identity objective.
    model.projector.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay)
    static_metadata = {key: dict(identity_sha256=r['identity_sha256'], source_identity=r['source_identity'],
                                identity_checkpoint_sha256=r['identity_checkpoint_sha256'],
                                global_unit_ids=r['units'].global_unit_id.tolist()) for key, r in records.items()}
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(objective='Poisson forecasting plus detached forecast state-swap geometry; no contrastive identity learning',
                    identity_definition='Frozen L2-normalized 128D recording-mean pre-projector embeddings from the all-recording NuCLR run',
                    encoder_definition='Existing PopulationForecastNuCLR, trained from scratch for dynamic states; original state pooling and decoder retained',
                    geometry_definition='Original within-recording state substitution and symmetric forecast NLL harm; no cross-recording alignment term added',
                    evaluation_scope='Held-out time for dynamic fitting; fixed identities and their source encoder used all recordings and times',
                    labels='No trial, anatomical, or cell-type labels enter training')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    history, gradient_check = [], None
    began = time.monotonic()
    print(f'Training {len(records)} recordings / {sum(len(r["units"]) for r in records.values()):,} fixed identities; '
          f'{cfg.model.forecast_state_dim}D dynamic state; {cfg.epochs} epochs', flush=True)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        rng = np.random.default_rng(cfg.seed + epoch)
        schedule = []
        for key, record in records.items():
            starts = window_starts(record, cfg, 'train', rng)
            if len(starts) < 3:
                raise ValueError(f'Too few training states for geometry: {key}')
            batches = [starts[i:i + cfg.batch_size] for i in range(0, len(starts), cfg.batch_size)]
            if len(batches) > 1 and len(batches[-1]) < 3:
                tail = batches.pop()
                batches[-1] = np.concatenate([batches[-1], tail])
            schedule.extend((key, starts) for starts in batches)
        rng.shuffle(schedule)
        if cfg.get('max_steps_per_epoch'):
            schedule = schedule[:int(cfg.max_steps_per_epoch)]
        totals = np.zeros(4)
        windows, triplets, ranking = 0, 0, 0.
        active = epoch > cfg.geometry.warmup_epochs
        for step, (key, starts) in enumerate(schedule, 1):
            counts, identity, mask, target = make_batch(records[key], starts, cfg, rng)
            optimizer.zero_grad(set_to_none=True)
            state = model(counts, mask).population_state
            rates = model.forecaster(identity, state[:, None].expand(-1, identity.shape[1], -1))
            forecast = poisson_nll(rates, target).masked_select(mask[..., None].expand_as(rates)).mean()
            geometry = forecast.new_zeros(())
            stats = dict(geometry_triplets=0, geometry_ranking_accuracy=0.)
            if active:
                harm = symmetric_swap_harm(model.forecaster, identity, state, target, mask, cfg.geometry.chunk_size)
                geometry, stats = swap_ranking_loss(state, harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                if gradient_check is None and stats['geometry_triplets']:
                    grad = torch.autograd.grad(geometry, model.forecaster.state_encoder[1].weight, retain_graph=True)[0]
                    norm = grad.norm().item()
                    if math.isfinite(norm) and norm > 0:
                        gradient_check = dict(epoch=epoch, norm=norm, triplets=stats['geometry_triplets'])
                        print(f'Geometry gradient reaches dynamic state encoder: {norm:.6g}', flush=True)
            loss = forecast + cfg.geometry.weight * geometry
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            n = len(starts)
            totals[:3] += n * np.array([loss.item(), forecast.item(), geometry.item()])
            windows += n
            triplets += stats['geometry_triplets']
            ranking += stats['geometry_triplets'] * stats['geometry_ranking_accuracy']
            if step == 1 or step % 500 == 0:
                print(f'Epoch {epoch}/{cfg.epochs}, step {step}/{len(schedule)}: forecast={forecast.item():.4f}, '
                      f'geometry={geometry.item():.4f}, elapsed={time.monotonic() - began:.0f}s', flush=True)
        for key, record in records.items():
            if hashlib.sha256(record['identities'].tobytes()).hexdigest() != record['identity_sha256']:
                raise RuntimeError(f'Fixed neuron identities changed: {key}')
        row = dict(epoch=epoch, steps=len(schedule), windows=windows, total_loss=totals[0] / windows,
                   forecast_nll=totals[1] / windows, geometry_loss=totals[2] / windows,
                   geometry_active=active, geometry_triplets=triplets,
                   geometry_ranking_accuracy=ranking / triplets if triplets else np.nan,
                   elapsed_s=time.monotonic() - began)
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training.csv', index=False)
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), config=resolved,
                     recordings=static_metadata, geometry_gradient=gradient_check)
        (output / 'ckpt').mkdir(exist_ok=True)
        path = output / 'ckpt' / f'epoch_{epoch:04d}.pt'
        temporary = path.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(path)
        latest = output / 'checkpoint.pt'
        link = output / 'checkpoint.link.tmp'
        link.symlink_to(path.relative_to(output))
        link.replace(latest)
        print(f'Epoch {epoch} saved: forecast={row["forecast_nll"]:.5f}, '
              f'geometry ranking={row["geometry_ranking_accuracy"]:.3f}; frozen identities verified', flush=True)
    if gradient_check is None:
        raise RuntimeError('No geometry gradient reached the dynamic state encoder')
    if cfg.get('export', True):
        from src.experiments.forecasting.fixed_identity_export import export_results
        export_results(cfg, records, model.eval(), output)
    print(f'Completed: {output}', flush=True)
    return output
