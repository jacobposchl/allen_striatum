"""Frozen session-average neuron features with shared, cross-session trial geometry."""
from pathlib import Path
import time
import shutil

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import checkpoint_signature
from src.data.io import require_compute
from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.training.pooled_geometry import masked_error, reconstruction_geometry_loss
from src.training.cross_session_geometry import trial_substitution_harm
from src.experiments.reconstruction.pooled_data import prepare, load_cached, response_masks
from src.experiments.reconstruction.pooled_evaluate import evaluate, get_batch
from src.experiments.reconstruction.pooled_plots import loss_plot, write_gallery
from src.experiments.reconstruction.frozen_identities import export_identities
from src.experiments.reconstruction.frozen_neighbors import update_neighbors


def mixed_session_steps(records, batch_size, rng):
    """Use every trial once, mixing distinct recordings in every optimizer step."""
    queues = {}
    for key, record in records.items():
        rows = rng.permutation(len(record['trials']))
        chunks = [rows[a:a+batch_size] for a in range(0, len(rows), batch_size)]
        if len(chunks) > 1 and len(chunks[-1]) < 3:
            tail = chunks.pop()
            chunks[-1] = np.r_[chunks[-1], tail]
        queues[key] = chunks
    work = []
    while len(queues) >= 2:
        keys = list(queues)
        rng.shuffle(keys)
        keys.sort(key=lambda key: len(queues[key]), reverse=True)
        step = []
        for key in keys[:2]:
            step.append((key, torch.from_numpy(queues[key].pop())))
            if not queues[key]:
                del queues[key]
        work.append(step)
    if queues:
        key, chunks = next(iter(queues.items()))
        if len(chunks) != 1 or not work:
            raise ValueError('Recording imbalance prevents mixed steps without trial repetition')
        work[-1].append((key, torch.from_numpy(chunks[0])))
    rng.shuffle(work)
    assert all(len({key for key, _ in step}) >= 2 for step in work)
    return work


def run(cfg, smoke=False, resume=False):
    require_compute()
    if cfg.sessions_per_step != 2 or len(cfg.data.recordings) < 2:
        raise ValueError('This run requires two recording batches per mixed step')
    if cfg.epochs < 1 or cfg.batch_size < 3 or not 0 < cfg.masking.fraction < 1:
        raise ValueError('Invalid epochs, batch size or masking fraction')
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_float32_matmul_precision('high')
    output = Path(cfg.output)
    saved = None
    if resume:
        saved = torch.load(output/'checkpoint.pt', map_location='cpu', weights_only=False)
        if smoke or saved['smoke']:
            raise ValueError('Smoke runs cannot be resumed')
        old = {k: v for k, v in saved['config'].items() if k not in {'epochs', 'evaluation_every'}}
        current = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k not in {'epochs', 'evaluation_every'}}
        if old != current or cfg.epochs <= saved['epoch']:
            raise ValueError('Resume permits only total epochs and evaluation frequency to change')
        if cfg.evaluation_every < 1:
            raise ValueError('Evaluation frequency must be positive')
        archive = output / f'config_epoch_{saved["epoch"]:04d}.yaml'
        if not archive.exists():
            shutil.copy2(output/'config.yaml', archive)
        OmegaConf.save(cfg, output/'config.yaml')
        records = load_cached(cfg, output)
        for key, record in records.items():
            with np.load(output/'frozen_identities'/f'{key}.npz') as arrays:
                if not np.array_equal(arrays['source_unit_row'], record['units'].source_unit_row):
                    raise ValueError('Cached identity order changed')
                record['pooled_identity'] = torch.from_numpy(arrays['embeddings'].copy())
        if checkpoint_signature(cfg.identity_checkpoint) != cfg.identity_source_sha256:
            raise ValueError('Frozen source checkpoint changed')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/'cache').mkdir()
        (output/'ckpt').mkdir()
        records = prepare(cfg, output)
        export_identities(cfg, records, output)
        cfg.method = dict(
            static='Frozen CP/ACB NuCLR; arithmetic mean of every complete non-overlapping 20-second eligible behavior window, including silent windows. Deterministic layer normalization before reconstruction. No neuron lookup parameters or trainable identity readout.',
            trial='One freshly initialized 3.5-second bout-aware population encoder, 64D trial state, and shared decoder for all recordings. No session-specific parameters or session-label inputs.',
            target='Old reconstruction task: -0.5 to +3 s bout-onset response, 100-ms baseline-relative firing changes, per-neuron RMS scale, -2 to -0.5 s baseline. Fixed full-cohort statistics.',
            masking='35% of 100-ms target bins masked in 200-ms blocks before all temporal/population encoding. Loss only on masked bins.',
            geometry='All trial pairs in a mixed-session step are candidates. Swap donor trial states while keeping recipient neurons, targets and masks. Symmetric detached reconstruction harm supervises shared trial-distance ranking. Frozen neuron geometry is not optimized.',
            sampling='Every eligible trial once per epoch, at least two sessions per optimizer step; condition-frequency reconstruction weights within each recording.',
            evaluation='Full-session identities and fitted-trial fixed-mask diagnostics; not held-out generalization. Shared parameters/cross-session geometry do not guarantee session invariance.')
        OmegaConf.save(cfg, output/'config.yaml')
    # Exporting a pretrained encoder must not alter shared-model initialization.
    torch.manual_seed(cfg.seed)
    model = FrozenIdentityReconstruction(cfg.backbone, **OmegaConf.to_container(cfg.model)).to(cfg.device)
    if any(isinstance(module, torch.nn.Embedding) for module in model.modules()):
        raise ValueError('Neuron/session lookup parameters are forbidden')
    identities = {key: model.static_codes(record['pooled_identity'].to(cfg.device)) for key, record in records.items()}
    frozen_copies = {key: value.clone() for key, value in identities.items()}
    for index, (key, record) in enumerate(records.items()):
        if model.backbone.time_bins != record['counts'].shape[-1] or model.response_bins != record['targets'].shape[-1]:
            raise ValueError('Reconstruction temporal dimensions disagree')
        record['diagnostic_mask'] = response_masks(record['targets'].shape,
            cfg.masking.fraction, cfg.masking.block_bins, cfg.seed+10000+index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                 weight_decay=cfg.optimizer.weight_decay)
    history, first_epoch, confirmed = [], 1, False
    if saved:
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng_state'])
        torch.cuda.set_rng_state_all(saved['cuda_rng_states'])
        history, first_epoch = saved['history'], saved['epoch']+1
        confirmed = saved['cross_session_geometry_gradient_confirmed']
    start_time = time.monotonic()
    elapsed_before = history[-1]['elapsed_s'] if history else 0
    final_epoch = 1 if smoke else int(cfg.epochs)
    evaluated_epochs = [row['epoch'] for row in history if 'diagnostic_mse' in row]
    for epoch in range(first_epoch, final_epoch+1):
        model.train()
        rng = np.random.default_rng(cfg.seed+epoch)
        masks = {key: response_masks(r['targets'].shape, cfg.masking.fraction,
                 cfg.masking.block_bins, cfg.seed+100*epoch+i) for i, (key, r) in enumerate(records.items())}
        work = mixed_session_steps(records, cfg.batch_size, rng)
        if smoke:
            work = work[:2]
        sums = {name: 0. for name in ['total_loss', 'reconstruction_loss', 'trial_geometry_loss']}
        total, cross_pairs = 0, 0
        active = smoke or epoch > cfg.geometry.warmup_epochs
        epoch_start = time.monotonic()
        for step_index, step in enumerate(work):
            optimizer.zero_grad(set_to_none=True)
            states, groups, terms, labels, sizes = [], [], [], [], []
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                for key, rows in step:
                    record = records[key]
                    neurons = torch.from_numpy(np.sort(rng.choice(len(record['units']),
                        min(cfg.max_units_per_batch, len(record['units'])), replace=False)))
                    values = get_batch(record, rows, cfg.device, neurons)
                    identity = identities[key][neurons.to(cfg.device)]
                    hidden = masks[key][rows][:, neurons].to(cfg.device)
                    targets = record['targets'][rows][:, neurons].to(cfg.device)
                    weights = record['weights'][rows].to(cfg.device)
                    prediction, trial = model(*values, hidden, identity, cfg.data.bin_size_s)
                    terms.append(masked_error(prediction, targets, hidden, weights)*len(rows))
                    states.append(trial)
                    selected = torch.as_tensor(np.sort(rng.choice(len(neurons),
                        min(cfg.geometry.neurons_per_batch, len(neurons)), replace=False)), device=cfg.device)
                    groups.append((identity[selected], targets[:, selected], hidden[:, selected]))
                    labels.extend([key]*len(rows)); sizes.append(len(rows))
                state = torch.cat(states)
                reconstruction = sum(terms)/sum(sizes)
                geometry = state.sum()*0
                if active:
                    harm = trial_substitution_harm(model, groups, state)
                    geometry, stats = reconstruction_geometry_loss(state, harm, cfg.geometry)
                    distinct = np.not_equal.outer(labels, labels)
                    cross_pairs += int(np.triu(distinct, 1).sum())
                    if not confirmed:
                        gradient = torch.autograd.grad(geometry, model.state_head[0].weight,
                                                       retain_graph=True)[0]
                        if gradient.norm() > 0 and distinct.any():
                            confirmed = True
                            print(f'Confirmed shared trial-geometry gradient with cross-session donors: {gradient.norm().item():.6f}', flush=True)
                loss = reconstruction + cfg.geometry.trial_weight*geometry
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective at epoch {epoch}, step {step_index}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            n = sum(sizes); total += n
            for name, value in [('total_loss', loss), ('reconstruction_loss', reconstruction), ('trial_geometry_loss', geometry)]:
                sums[name] += n*float(value.detach())
            if (step_index+1) % 50 == 0:
                print(f'Epoch {epoch}/{cfg.epochs} step {step_index+1}/{len(work)} loss={float(loss):.4f}', flush=True)
        if not smoke and total != sum(len(r['trials']) for r in records.values()):
            raise ValueError('An epoch omitted or repeated a trial')
        for key in identities:
            if identities[key].requires_grad or not torch.equal(identities[key], frozen_copies[key]):
                raise ValueError('Frozen identity changed during training')
        scores = {}
        do_evaluate = not smoke and (epoch == 1 or epoch % cfg.evaluation_every == 0 or epoch == final_epoch)
        if do_evaluate:
            scores = evaluate(model, records, cfg, output, epoch, make_plots=True, static_identities=identities)
            scores.update(update_neighbors(output, epoch))
            evaluated_epochs.append(epoch)
        row = dict(epoch=epoch, trials=total, steps=len(work), cross_session_pairs=cross_pairs,
                   geometry_active=active, epoch_s=time.monotonic()-epoch_start,
                   elapsed_s=elapsed_before+time.monotonic()-start_time,
                   **{name: value/total for name, value in sums.items()}, **scores)
        history.append(row)
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            config=OmegaConf.to_container(cfg, resolve=True), history=history, smoke=smoke,
            cross_session_geometry_gradient_confirmed=confirmed, torch_rng_state=torch.get_rng_state(),
            cuda_rng_states=torch.cuda.get_rng_state_all(),
            frozen_identity_signature=cfg.identity_source_sha256)
        torch.save(saved, output/'checkpoint.tmp')
        (output/'checkpoint.tmp').replace(output/'checkpoint.pt')
        if do_evaluate:
            torch.save(saved, output/'ckpt'/f'epoch_{epoch:04d}.pt')
            loss_plot(history, output, title='Frozen NuCLR identities · shared cross-session reconstruction')
            write_gallery(output, evaluated_epochs, records.keys(),
                title='Frozen NuCLR neuron identities + shared trial reconstruction',
                description=f'{len(records)} sessions · fixed session-average identities · no neuron lookup parameters · cross-session trial geometry.',
                diagnostic_note='Familiar-trial masked reconstruction diagnostics. Frozen neuron features use all eligible session windows; no claim of held-out generalization.')
            page = (output/'index.html').read_text().replace('Both latent spaces use reconstruction-aware geometry.',
                'Trial geometry uses donors from multiple sessions; neuron features remain frozen.')
            (output/'index.html').write_text(page)
        print(f'Epoch {epoch}/{cfg.epochs}: reconstruction={row["reconstruction_loss"]:.5f}, '
              f'geometry={row["trial_geometry_loss"]:.5f}, trials={total}, seconds={row["epoch_s"]:.1f}', flush=True)
    if not confirmed:
        raise RuntimeError('Cross-session geometry gradient was never confirmed')
    print(f'Completed: {output}', flush=True)
