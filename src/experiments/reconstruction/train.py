"""All-trial reconstruction training with an explicitly active geometry auxiliary."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.experiments.reconstruction.data import prepare, batch_trials
from src.models.population_forecast import poisson_nll
from src.models.trial_reconstruction import TrialReconstruction
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


def run(cfg):
    require_compute()
    if min(cfg.epochs, cfg.cpu_threads, cfg.identity_batch_size) < 1 or cfg.batch_size < 3:
        raise ValueError('Positive epoch/thread counts and batch size >=3 are required')
    if not (0 <= cfg.geometry.warmup_epochs < cfg.epochs) or min(cfg.geometry.weight, cfg.geometry.margin) <= 0:
        raise ValueError('Geometry must be active for at least one epoch with positive weight/margin')
    if cfg.geometry.min_harm_gap < 0 or cfg.geometry.chunk_size < 1:
        raise ValueError('Invalid geometry settings')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    OmegaConf.save(cfg, output / 'config.yaml')
    records, trials, identity_hash = prepare(cfg, output)
    # Reset after the frozen source encoder so initialization has its own reproducible seed.
    torch.manual_seed(cfg.seed)
    model = TrialReconstruction(**OmegaConf.to_container(cfg.model)).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                  weight_decay=cfg.optimizer.weight_decay)
    fixed_identities = {key: record['identities'].clone() for key, record in records.items()}
    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.update(identity_checkpoint_sha256=identity_hash, trials=len(trials),
                    units=sum(len(r['units']) for r in records.values()),
                    objective='Poisson reconstruction plus detached state-swap harm ranking. No new identity loss: session identity vectors are frozen.',
                    identity_definition='L2-normalized arithmetic mean of pretrained NuCLR embedding (before projector), from full-population one-second windows uniformly sampled throughout behavior, excluding optotagging.',
                    reconstruction_definition='Full observed cue +/-1 s is both encoder input and reconstruction target; 20-ms expected spike counts. All eligible trials are fitted. No claim of hidden-activity prediction.',
                    encoder_definition='New NuCLR-style encoder initialized from scratch; fixed identity vector added to each neuron token. A single 32D state is the only trial-dependent input to decoder.',
                    geometry_definition='Current decoder, detached symmetric increase in reconstruction NLL per neuron/bin after state substitution. Euclidean distance/sqrt(state_dim) ranked with margin. Mixed-session batches retain each query own identities and targets.',
                    labels='Choice and reward are metadata only; no behavioral labels enter model or geometry loss.')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    print(f'Training {len(trials)} trials / {len(records)} sessions / {resolved["units"]} units; '
          f'geometry active in epochs {cfg.geometry.warmup_epochs + 1}–{cfg.epochs}', flush=True)
    history = []
    start_time = time.monotonic()
    geometry_gradient = None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(trials))
        batches = [order[i:i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
        if len(batches[-1]) < 3:
            tail = batches.pop()
            batches[-1] = np.concatenate([batches[-1], tail])
        sums = np.zeros(4)
        triplets = 0
        active = epoch > cfg.geometry.warmup_epochs
        for indices in batches:
            counts, identities, mask = batch_trials(records, trials, indices, cfg.device)
            optimizer.zero_grad(set_to_none=True)
            states, rates = model(counts, identities, mask)
            per_trial = poisson_nll(rates, counts).masked_fill(~mask[..., None], 0).sum((1, 2)) / (mask.sum(1) * counts.shape[-1])
            reconstruction = per_trial.mean()
            geometry = reconstruction.new_zeros(())
            stats = dict(geometry_ranking_accuracy=0., geometry_triplets=0)
            if active:
                harm = symmetric_swap_harm(model.decode, identities, states, counts, mask, cfg.geometry.chunk_size)
                geometry, stats = swap_ranking_loss(states, harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                if geometry_gradient is None and stats['geometry_triplets']:
                    gradient = torch.autograd.grad(geometry, model.state_encoder[1].weight, retain_graph=True)[0]
                    if gradient.norm().item() > 0:
                        geometry_gradient = dict(epoch=epoch, norm=gradient.norm().item(), triplets=stats['geometry_triplets'])
                        print(f'Confirmed geometry gradient reaches state encoder: norm={geometry_gradient["norm"]:.5g}', flush=True)
            loss = reconstruction + cfg.geometry.weight * geometry
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            n = len(indices)
            sums[:3] += n * np.array([loss.item(), reconstruction.item(), geometry.item()])
            sums[3] += stats['geometry_ranking_accuracy'] * stats['geometry_triplets']
            triplets += stats['geometry_triplets']
        row = dict(epoch=epoch, steps=len(batches), trials=len(trials), total_loss=sums[0] / len(trials),
                   reconstruction_nll=sums[1] / len(trials), geometry_active=active,
                   geometry_loss=sums[2] / len(trials), geometry_triplets=triplets,
                   geometry_ranking_accuracy=sums[3] / triplets if triplets else np.nan,
                   elapsed_s=time.monotonic() - start_time)
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training.csv', index=False)
        for key, record in records.items():
            if record['identities'].requires_grad or not torch.equal(record['identities'], fixed_identities[key]):
                raise RuntimeError('Frozen identity embeddings changed')
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), config=resolved,
                     identities=fixed_identities, geometry_gradient=geometry_gradient,
                     recordings={key: dict(source_identity=r['source_identity'],
                                           source_unit_rows=r['units'].source_unit_row.to_list()) for key, r in records.items()})
        torch.save(saved, output / 'checkpoint.tmp')
        (output / 'checkpoint.tmp').replace(output / 'checkpoint.pt')
        print(f'Epoch {epoch:2d}/{cfg.epochs}: reconstruction={row["reconstruction_nll"]:.4f}; '
              f'geometry={row["geometry_loss"]:.4f}; rank={row["geometry_ranking_accuracy"]:.3f}; '
              f'triplets={triplets:,}; elapsed={row["elapsed_s"]:.0f}s', flush=True)
    if geometry_gradient is None:
        raise RuntimeError('Training completed without an effective geometry gradient')
    from src.experiments.reconstruction.evaluate import evaluate
    evaluate(cfg, records, trials, model, output, pd.DataFrame(history))
    print(f'Saved completed reconstruction experiment: {output}', flush=True)
    return output
