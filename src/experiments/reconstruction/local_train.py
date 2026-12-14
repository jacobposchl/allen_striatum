"""Fit shared and neuron-by-trial states, with independent geometry diagnostics."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.experiments.reconstruction.data import load_prepared_run
from src.models.local_trial_reconstruction import LocalTrialReconstruction
from src.models.population_forecast import poisson_nll
from src.training.population_geometry import swap_ranking_loss
from src.training.local_reconstruction_geometry import population_swap_harm, local_swap_harm, local_ranking_loss


def session_batches(records, batch_size, rng):
    """Same-session batches align neuron identities for local-state substitution."""
    batches = []
    for key, record in records.items():
        order = rng.permutation(len(record['counts']))
        parts = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if len(parts) > 1 and len(parts[-1]) < 3:
            tail = parts.pop()
            parts[-1] = np.concatenate([parts[-1], tail])
        batches.extend((key, ids) for ids in parts)
    rng.shuffle(batches)
    return batches


def run(cfg):
    require_compute()
    if cfg.epochs < 1 or cfg.batch_size < 3 or cfg.cpu_threads < 1:
        raise ValueError('Positive epochs/threads and batch size >=3 are required')
    if not 0 <= cfg.geometry.warmup_epochs < cfg.epochs:
        raise ValueError('Geometry must be active for at least one epoch')
    if min(cfg.geometry.population_weight, cfg.geometry.local_weight, cfg.geometry.margin) <= 0:
        raise ValueError('Both geometry weights and margin must be positive')
    if cfg.geometry.min_harm_gap < 0 or cfg.geometry.chunk_size < 1:
        raise ValueError('Invalid geometry gap or chunk size')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    torch.set_num_threads(cfg.cpu_threads)
    records, data_hash = load_prepared_run(cfg, output)
    fixed_identities = {key: r['identities'].clone() for key, r in records.items()}
    identity_device = {key: r['identities'].to(cfg.device) for key, r in records.items()}
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = LocalTrialReconstruction(**OmegaConf.to_container(cfg.model)).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                  weight_decay=cfg.optimizer.weight_decay)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    total_trials = sum(len(r['counts']) for r in records.values())
    resolved.update(data_checkpoint_sha256=data_hash, trials=total_trials,
                    units=sum(len(r['units']) for r in records.values()),
                    local_definition=f'Per-neuron temporal features BEFORE population attention, flattened in time order, conditioned on fixed identity and population state, compressed to {cfg.model.local_dim}D. No per-trial lookup parameters.',
                    objective='Poisson count reconstruction plus detached population and within-neuron local state swap-harm rankings. All eligible fitted trials; full observed input, no masking.',
                    population_geometry='Swap population state while holding query neuron identity and local activity features fixed; recompute local code using donor context. Rank global state distances by mean reconstruction harm.',
                    local_geometry='Within-session, same-neuron local-code substitutions; query population state stays fixed. Rank local distances by per-neuron reconstruction harm; equal weighting of eligible neurons.',
                    batching='Shuffle same-session batches across all four sessions; every trial once per epoch. Both geometry objectives compare within-session trials.',
                    regularization='No local-code dropout or penalty added to force population usage. Fixed pretrained identities; all new encoder/decoder weights initialized from scratch.',
                    interpretation='Descriptive reconstruction, not hidden-activity prediction. Local geometry is conditional substitution harm and is not explicitly rate-normalized.')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    print(f'Training {total_trials} trials / {len(records)} sessions / {resolved["units"]} units; '
          f'{cfg.model.state_dim}D population + {cfg.model.local_dim}D neuron-by-trial state', flush=True)
    history, geometry_gradients = [], {}
    start = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batches = session_batches(records, cfg.batch_size, np.random.default_rng(cfg.seed + epoch))
        totals = dict(loss=0., reconstruction_nll=0., population_loss=0., local_loss=0.)
        triplets, correct = dict(population=0, local=0), dict(population=0., local=0.)
        active = epoch > cfg.geometry.warmup_epochs
        for key, ids in batches:
            counts = torch.as_tensor(records[key]['counts'][ids].astype(np.float32), device=cfg.device)
            identities = identity_device[key][None].expand(len(ids), -1, -1)
            mask = torch.ones(counts.shape[:2], device=cfg.device, dtype=torch.bool)
            optimizer.zero_grad(set_to_none=True)
            states, local, rates, features = model(counts, identities, mask)
            reconstruction = poisson_nll(rates, counts).mean()
            population_loss = local_loss = reconstruction.new_zeros(())
            if active:
                population_harm = population_swap_harm(model, identities, states, features, counts, cfg.geometry.chunk_size)
                local_harm = local_swap_harm(model, identities, states, local, counts, cfg.geometry.chunk_size)
                population_loss, population_stats = swap_ranking_loss(states, population_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                local_loss, local_stats = local_ranking_loss(local, local_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                for name, loss_value, stats, parameter in [
                    ('population', population_loss, population_stats, model.state_encoder[1].weight),
                    ('local', local_loss, local_stats, model.local_encoder[2].weight),
                ]:
                    triplets[name] += stats['geometry_triplets']
                    correct[name] += stats['geometry_ranking_accuracy'] * stats['geometry_triplets']
                    if name not in geometry_gradients and stats['geometry_triplets']:
                        gradient = torch.autograd.grad(loss_value, parameter, retain_graph=True)[0]
                        if gradient.norm().item() > 0:
                            geometry_gradients[name] = dict(epoch=epoch, norm=gradient.norm().item())
                            print(f'Confirmed {name} geometry gradient: {gradient.norm().item():.5g}', flush=True)
            loss = reconstruction + cfg.geometry.population_weight * population_loss + cfg.geometry.local_weight * local_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for name, value in [('loss', loss), ('reconstruction_nll', reconstruction),
                                ('population_loss', population_loss), ('local_loss', local_loss)]:
                totals[name] += len(ids) * value.item()
        row = dict(epoch=epoch, steps=len(batches), trials=total_trials, geometry_active=active,
                   elapsed_s=time.monotonic() - start, **{name: value / total_trials for name, value in totals.items()})
        for name in triplets:
            row[name + '_triplets'] = triplets[name]
            row[name + '_ranking_accuracy'] = correct[name] / triplets[name] if triplets[name] else np.nan
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training.csv', index=False)
        for key, record in records.items():
            if record['identities'].requires_grad or not torch.equal(identity_device[key].cpu(), fixed_identities[key]):
                raise RuntimeError('Frozen identity vectors changed')
        checkpoint = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                          config=resolved, identities=fixed_identities, geometry_gradients=geometry_gradients,
                          recordings={key: dict(source_identity=r['source_identity'], source_unit_rows=r['units'].source_unit_row.to_list())
                                      for key, r in records.items()})
        torch.save(checkpoint, output / 'checkpoint.tmp')
        (output / 'checkpoint.tmp').replace(output / 'checkpoint.pt')
        print(f'Epoch {epoch:2d}/{cfg.epochs}: NLL={row["reconstruction_nll"]:.4f}; '
              f'population rank={row["population_ranking_accuracy"]:.3f}; '
              f'local rank={row["local_ranking_accuracy"]:.3f}; elapsed={row["elapsed_s"]:.0f}s', flush=True)
    if set(geometry_gradients) != {'population', 'local'}:
        raise RuntimeError('Training finished without verified gradients for both geometry objectives')
    if history[-1]['population_triplets'] == 0:
        print('Population geometry has no final-epoch comparisons above the configured harm gap; inspect pathway controls.', flush=True)
    from src.experiments.reconstruction.local_evaluate import evaluate
    evaluate(cfg, records, model, output, pd.DataFrame(history))
    print(f'Completed {cfg.epochs}-epoch experiment: {output}', flush=True)
    return output
