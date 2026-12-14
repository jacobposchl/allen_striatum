"""All-trial training with epoch-refreshed pooled features and dual swap geometry."""
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint, checkpoint_signature
from src.data.io import require_compute
from src.models.pooled_trial_reconstruction import PooledTrialReconstruction
from src.training.contrastive import symmetric_nuclr_loss
from src.training.pooled_geometry import geometry_losses, masked_error
from src.experiments.reconstruction.pooled_data import prepare, load_cached, response_masks
from src.experiments.reconstruction.pooled_evaluate import pooled_features, get_batch, evaluate
from src.experiments.reconstruction.pooled_plots import loss_plot, write_gallery


def batches(records, batch_size, rng):
    result = []
    for key, record in records.items():
        order = rng.permutation(len(record['trials']))
        chunks = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        if len(chunks[-1]) < 3:
            tail = chunks.pop()
            chunks[-1] = np.r_[chunks[-1], tail]
        result.extend((key, torch.from_numpy(rows)) for rows in chunks)
    rng.shuffle(result)
    return result


def restore_training_state(model, optimizer, saved):
    """Restore learned weights and Adam moments, plus RNG state when available."""
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    if 'torch_rng_state' in saved:
        torch.set_rng_state(saved['torch_rng_state'])
        if torch.cuda.is_available() and saved.get('cuda_rng_states'):
            torch.cuda.set_rng_state_all(saved['cuda_rng_states'])
    else:
        # Earlier checkpoints predate RNG persistence. Epoch-based masks and
        # sampling still continue exactly; dropout uses a fresh random stream.
        torch.manual_seed(int(saved['config']['seed']) + int(saved['epoch']))
        print('Checkpoint has no RNG state; resuming weights/optimizer with fresh dropout randomness.', flush=True)


def run(cfg, smoke=False, resume=False):
    require_compute()
    if cfg.epochs < 1 or cfg.batch_size < 3 or not 0 < cfg.masking.fraction < 1:
        raise ValueError('Require positive epochs, >=3 trials per batch, and partial masking')
    if not 0 <= cfg.geometry.warmup_epochs < cfg.epochs:
        raise ValueError('Geometry must be enabled before the final epoch')
    output = Path(cfg.output)
    saved = None
    if resume:
        if smoke:
            raise ValueError('Smoke mode cannot resume an existing run')
        saved = load_checkpoint(output / 'checkpoint.pt')
        previous = {k: v for k, v in saved['config'].items() if k not in ('epochs', 'method')}
        current = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items()
                   if k not in ('epochs', 'method')}
        if previous != current:
            raise ValueError('Resume requires the original configuration; only epochs may change')
        if cfg.epochs <= saved['epoch']:
            raise ValueError(f'Target epochs must exceed completed epoch {saved["epoch"]}')
        if [row['epoch'] for row in saved['history']] != list(range(1, saved['epoch'] + 1)):
            raise ValueError('Checkpoint history is incomplete or does not match its epoch')
        archive = output / f'checkpoint_epoch_{saved["epoch"]:04d}.pt'
        if not archive.exists():
            shutil.copy2(output / 'checkpoint.pt', archive)
        if not (output / f'config_epoch_{saved["epoch"]:04d}.yaml').exists():
            OmegaConf.save(OmegaConf.create(saved['config']), output / f'config_epoch_{saved["epoch"]:04d}.yaml')
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'cache').mkdir()
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    torch.set_float32_matmul_precision('high')
    pretrained = load_checkpoint(cfg.checkpoint)
    cfg.method = dict(
        static='Arithmetic mean of shared encoder window embeddings; shared trainable readout; no neuron lookup parameters.',
        pooling='Masked features pooled over all eligible trials, refreshed at each epoch. Within each epoch reconstruction/geometry train the shared static readout; NuCLR and reconstruction train the backbone. Diagnostics refresh pooling using current weights and fixed masks.',
        trial='Shared population trial latent preserves temporal token order. No neuron-specific trial code.',
        target='100-ms signed rate change from -2 to -0.5 s baseline, divided by per-neuron RMS change with a floor. Baseline shrinkage and scale are fixed dataset statistics.',
        alignment='First detected combined-spout bout onset at/after cue, before trial end. Gap >0.5 s separates bouts. One sample per eligible trial.',
        masking='200-ms blocks, randomized each training epoch; identical masks before both pooled-feature and trial encoding. Diagnostic masks fixed across epochs.',
        evaluation='All eligible trials fitted; fixed-mask reconstruction diagnostics on familiar trials, not held-out-trial generalization. All quantitative response errors use unsmoothed targets.',
        geometry='Detached symmetric substitution harm, scored on masked normalized changes. Trial substitutions hold neuron codes fixed; neuron substitutions hold trial codes fixed.',
        sampling='Every eligible trial once per epoch; random neuron subsets when required by max_units_per_batch. Inverse condition-frequency reconstruction weighting.',
        checkpoint_sha256=checkpoint_signature(cfg.checkpoint))
    OmegaConf.save(cfg, output / 'config.yaml')
    records = load_cached(cfg, output) if resume else prepare(cfg, output)
    model = PooledTrialReconstruction(pretrained, **OmegaConf.to_container(cfg.model)).to(cfg.device)
    if model.backbone.time_bins * cfg.data.bin_size_s != cfg.data.response_stop_s - cfg.data.response_start_s:
        raise ValueError('Response window must match pretrained temporal dimensions')
    if not np.isclose(model.backbone.bins_per_latent * cfg.data.bin_size_s, cfg.data.response_bin_s):
        raise ValueError('Response bins must correspond to the pretrained token width')
    if smoke:
        for record in records.values():
            for name in ('counts', 'baseline', 'targets'):
                record[name] = record[name][:12, :48]
            record['scale'] = record['scale'][:48]
            record['events'], record['weights'] = record['events'][:12], record['weights'][:12]
            record['trials'], record['units'] = record['trials'].iloc[:12], record['units'].iloc[:48]
    for index, record in enumerate(records.values()):
        record['diagnostic_mask'] = response_masks(record['targets'].shape, cfg.masking.fraction,
                                                   cfg.masking.block_bins, cfg.seed + 10000 + index)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                 weight_decay=cfg.optimizer.weight_decay)
    history, confirmed = [], set()
    first_epoch, elapsed_before = 1, 0.
    if resume:
        restore_training_state(model, optimizer, saved)
        history = list(saved['history'])
        confirmed = set(saved['geometry_gradient_confirmed'])
        first_epoch = int(saved['epoch']) + 1
        elapsed_before = history[-1]['elapsed_s']
        print(f'Resuming epoch {first_epoch}/{cfg.epochs}; model and optimizer restored', flush=True)
    start = time.monotonic()
    final_epoch = 1 if smoke else int(cfg.epochs)
    for epoch in range(first_epoch, final_epoch + 1):
        print(f'Epoch {epoch}/{cfg.epochs}: refreshing masked pooled static features', flush=True)
        masks, pools = {}, {}
        for index, (key, record) in enumerate(records.items()):
            masks[key] = response_masks(record['targets'].shape, cfg.masking.fraction,
                                        cfg.masking.block_bins, cfg.seed + epoch * 100 + index)
            pools[key] = pooled_features(model, record, masks[key], cfg).clone()
        model.train()
        rng = np.random.default_rng(cfg.seed + epoch)
        work = batches(records, cfg.batch_size, rng)
        if smoke:
            work = work[:1]
        sums = {name: 0. for name in ['total_loss', 'reconstruction_loss', 'contrastive_loss',
                                     'trial_geometry_loss', 'neuron_geometry_loss', 'identity_accuracy']}
        total = 0
        active = smoke or epoch > cfg.geometry.warmup_epochs
        for step, (key, rows) in enumerate(work):
            record = records[key]
            neurons = torch.from_numpy(np.sort(rng.choice(len(record['units']),
                min(cfg.max_units_per_batch, len(record['units'])), replace=False)))
            values = get_batch(record, rows, cfg.device, neurons)
            hidden = masks[key][rows][:, neurons].to(cfg.device)
            targets = record['targets'][rows][:, neurons].to(cfg.device)
            weights = record['weights'][rows].to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                predicted, identity, states, projections = model(*values, hidden, pools[key][neurons.to(cfg.device)], cfg.data.bin_size_s)
                reconstruction = masked_error(predicted, targets, hidden, weights)
                count, units = projections.shape[:2]
                anchors = torch.arange(units, device=cfg.device)[None].expand(count, -1)
                valid = torch.ones_like(anchors, dtype=torch.bool)
                contrastive, accuracy, _, _ = symmetric_nuclr_loss(
                    projections, projections.roll(1, 0), anchors, anchors, valid, valid, valid,
                    temperature=cfg.loss.temperature)
                trial_loss = neuron_loss = reconstruction.new_zeros(())
                if active:
                    selected = torch.as_tensor(rng.choice(units, min(cfg.geometry.neurons_per_batch, units), replace=False), device=cfg.device)
                    trial_loss, neuron_loss, ts, ns, _, _ = geometry_losses(
                        model, identity, states, targets, hidden, selected, weights, cfg.geometry)
                    for name, loss, parameter, stats in [
                        ('trial', trial_loss, model.state_head[2].weight, ts),
                        ('neuron', neuron_loss, model.static_head[1].weight, ns)]:
                        if name not in confirmed and stats['geometry_triplets']:
                            gradient = torch.autograd.grad(loss, parameter, retain_graph=True)[0]
                            if gradient.norm().item() > 0:
                                confirmed.add(name)
                                print(f'Confirmed {name} geometry gradient: {gradient.norm().item():.5g}', flush=True)
                loss = (reconstruction + cfg.loss.contrastive_weight * contrastive +
                        cfg.geometry.trial_weight * trial_loss + cfg.geometry.neuron_weight * neuron_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for name, value in [('total_loss', loss), ('reconstruction_loss', reconstruction),
                                ('contrastive_loss', contrastive), ('trial_geometry_loss', trial_loss),
                                ('neuron_geometry_loss', neuron_loss), ('identity_accuracy', accuracy)]:
                sums[name] += len(rows) * float(value.detach())
            total += len(rows)
            if (step + 1) % 50 == 0 or step + 1 == len(work):
                print(f'Epoch {epoch} step {step + 1}/{len(work)}: reconstruction={sums["reconstruction_loss"] / total:.4f}; '
                      f'identity={sums["contrastive_loss"] / total:.4f}', flush=True)
        scores = evaluate(model, records, cfg, output, epoch, make_plots=not smoke)
        row = dict(epoch=epoch, trials=total, elapsed_s=elapsed_before + time.monotonic() - start,
                   geometry_active=active, **{name: value / total for name, value in sums.items()}, **scores)
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False)
        loss_plot(history, output)
        write_gallery(output, range(1, epoch + 1), records.keys())
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     config=OmegaConf.to_container(cfg, resolve=True), backbone_config=pretrained['config'],
                     history=history, geometry_gradient_confirmed=sorted(confirmed),
                     torch_rng_state=torch.get_rng_state(),
                     cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        temporary = output / 'checkpoint.tmp'
        torch.save(saved, temporary)
        temporary.replace(output / 'checkpoint.pt')
        print(f'EPOCH_COMPLETE {epoch}: diagnostic MSE={scores["diagnostic_mse"]:.4f}; '
              f'elapsed={row["elapsed_s"]:.0f}s; figures={output / "epochs" / f"epoch_{epoch:02d}"}', flush=True)
    if confirmed != {'trial', 'neuron'}:
        raise RuntimeError('Both geometry objectives must demonstrate nonzero encoder/readout gradients')
    print(f'COMPLETED {final_epoch} epochs: {output}', flush=True)
    return output
