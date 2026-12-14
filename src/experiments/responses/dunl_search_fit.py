"""Resumable DUNL fitting with equal-unit sampling and guarded masked prediction."""
import gc
import time

import numpy as np
import torch
from omegaconf import OmegaConf

from src.experiments.responses.dunl_responses import pack_trials, score
from src.models.dunl_response import make_model, predict


def candidate_name(spec):
    return (f"k{spec['kernels']:02d}_l{spec['length']}_s{spec['sparsity']:g}"
            f"_r{spec['steps']}_seed{spec['seed']}")


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def save_checkpoint(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def prepare_data(sessions, allowed, backgrounds, device, limit=None):
    data = pack_trials(sessions, allowed, device)
    if limit is not None:
        # Fixed time-spaced validation examples cover the entire recording.
        selected = np.concatenate([rows[np.unique(np.linspace(0, len(rows)-1,
                                     min(limit, len(rows))).round().astype(int))]
                                   for rows in data['rows']])
        for name in ['counts', 'unit', 'phase', 'trial']:
            data[name] = data[name][selected]
        data['rows'] = [np.flatnonzero(data['unit'] == i) for i in range(len(backgrounds))]
    data['background'] = torch.as_tensor(backgrounds[:, None], dtype=torch.float32, device=device)
    return data


def backward_batch(model, data, selected, phases, masks, microbatch, smoothness):
    """Accumulate an effective batch with identical loss weighting at any chunk size."""
    target_bins = sum(masks[i][1].sum() for i in phases)
    loss_sum = 0.
    for offset in range(0, len(selected), microbatch):
        indices = selected[offset:offset+microbatch]
        local_phases = phases[offset:offset+microbatch]
        y = data['counts'][indices]
        observed = torch.as_tensor(np.stack([masks[i][0] for i in local_phases])[:, None],
                                   dtype=y.dtype, device=y.device)
        target = torch.as_tensor(np.stack([masks[i][1] for i in local_phases])[:, None],
                                 dtype=y.dtype, device=y.device)
        background = data['background'][data['unit'][indices]]
        log_rate, code = predict(model, y, observed, background)
        loss = ((log_rate.exp()-y*log_rate)*target).sum()/target_bins
        loss += (len(indices)/len(selected)*smoothness
                 *(model.H[..., 1:]-model.H[..., :-1]).square().sum()/len(model.H))
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite masked Poisson loss')
        loss.backward()
        loss_sum += float(loss.detach())
        del loss, log_rate, code, y, observed, target, background
    return loss_sum


def fit_candidate(reference, spec, data, validation, scales, masks, cfg, cache,
                  fixed_epochs=None):
    """Resume exact optimizer/sampling state; stop on validation, never on test data."""
    fit_cfg = OmegaConf.merge(cfg, {'unrolling_steps': spec['steps']})
    path = cache / (candidate_name(spec) + ('_refit.pt' if fixed_epochs else '.pt'))
    torch.manual_seed(spec['seed'])
    rng = np.random.default_rng(spec['seed'])
    model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'],
                       fit_cfg, data['counts'].device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    history, best, best_epoch, best_state, start_epoch, elapsed = [], np.inf, 0, None, 1, 0.
    batch_size = int(cfg.batch_size)
    microbatch = batch_size
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['complete']:
            model.load_state_dict(saved['best_state'])
            return model, saved
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng_state']
        history, best, best_epoch = saved['history'], saved['best'], saved['best_epoch']
        best_state, start_epoch = saved['best_state'], saved['epoch']+1
        elapsed, microbatch = saved['elapsed'], saved['microbatch']
    limit = int(fixed_epochs or cfg.epochs)
    while limit < start_epoch:
        limit += int(cfg.extension_epochs)
    print(f"Fit {candidate_name(spec)} from epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, int(fixed_epochs or cfg.maximum_epochs)+1):
        began = time.monotonic()
        model.train()
        rows = np.concatenate([rng.choice(r, min(len(r), cfg.trials_per_unit_per_epoch),
                                         replace=False) for r in data['rows']])
        rng.shuffle(rows)
        losses = []
        for start in range(0, len(rows), batch_size):
            selected = rows[start:start+batch_size]
            phases = rng.integers(len(masks), size=len(selected))
            while True:
                optimizer.zero_grad(set_to_none=True)
                try:
                    loss_sum = backward_batch(model, data, selected, phases, masks,
                                              microbatch, cfg.kernel_smoothness)
                    break
                except torch.OutOfMemoryError:
                    optimizer.zero_grad(set_to_none=True)
                    if microbatch <= 8:
                        raise
                    microbatch //= 2
                    print(f"  GPU memory: retry effective batch {batch_size} in chunks of {microbatch}", flush=True)
                # Leaving the exception handler releases its failed autograd graph.
                gc.collect()
                torch.cuda.empty_cache()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            model.normalize_kernel()
            losses.append(loss_sum)
        mse = (float(score(model, validation, scales, masks, fit_cfg).mse.mean())
               if fixed_epochs is None else np.nan)
        seconds = time.monotonic()-began
        elapsed += seconds
        history.append(dict(epoch=epoch, training_nll=np.mean(losses), validation_mse=mse,
                            seconds=seconds, microbatch=microbatch))
        if fixed_epochs is not None or mse < best-cfg.minimum_improvement:
            best, best_epoch, best_state = mse, epoch, cpu_state(model)
        converged = fixed_epochs is None and epoch-best_epoch >= cfg.patience
        complete = converged or fixed_epochs is not None and epoch == fixed_epochs
        if epoch == limit and not complete:
            if epoch >= cfg.maximum_epochs:
                raise RuntimeError(f'{candidate_name(spec)} still improving at {epoch} epochs; extend maximum_epochs')
            limit = min(limit+int(cfg.extension_epochs), int(cfg.maximum_epochs))
            print(f"  Continuing improving fit to at most {limit} epochs", flush=True)
        saved = dict(spec=spec, epoch=epoch, best=best, best_epoch=best_epoch,
                     best_state=best_state, state=cpu_state(model), optimizer=optimizer.state_dict(),
                     rng_state=rng.bit_generator.state, history=history, complete=complete,
                     elapsed=elapsed, microbatch=microbatch, converged=converged)
        save_checkpoint(saved, path)
        if epoch == 1 or epoch % 10 == 0 or complete or seconds > 30:
            print(f"  epoch {epoch}: validation={mse:.6f}, best={best:.6f} at {best_epoch}, "
                  f"{seconds:.1f}s/epoch", flush=True)
        if complete:
            break
    model.load_state_dict(best_state)
    return model, saved

