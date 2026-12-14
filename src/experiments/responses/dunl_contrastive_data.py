"""Frozen DUNL contribution traces and behavior for all original trial partitions."""
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.models.dunl_response import load_reference, make_model, predict
from src.experiments.responses.dunl_event_timing import load_session
from src.experiments.responses.dunl_kernel_occupancy import kernel_contributions


BEHAVIOR_COLUMNS = ['log_response_delay', 'log_licks_early', 'log_licks_middle',
    'log_licks_late', 'lick_centroid', 'previous_reward', 'recent_reward_fraction',
    'previous_same_choice', 'previous_responded', 'chosen_reward_probability']


def add_behavior(trials, lick_times, recording, cfg):
    with Recording(resolve(cfg.recording_root)/(recording+'.h5')) as rec:
        history = read_trials(rec, 0.)
    valid = history.animal_response.isin([0, 1]) & history.rewarded.isin([0, 1])
    rewards = history.rewarded.where(valid).shift(1)
    history['previous_reward'] = rewards
    history['recent_reward_fraction'] = rewards.rolling(3, min_periods=1).mean()
    history['previous_responded'] = valid.shift(1).astype(float)
    history['previous_same_choice'] = np.where(valid.shift(1, fill_value=False),
        history.animal_response.eq(history.animal_response.shift(1)).astype(float), np.nan)
    columns = ['previous_reward', 'recent_reward_fraction', 'previous_responded', 'previous_same_choice']
    trials = trials.merge(history[['source_trial_row', *columns]], on='source_trial_row', validate='one_to_one')
    trials['log_response_delay'] = np.log(trials.response_latency_s.clip(lower=.001))
    for name, lo, hi in [('early', 0, 1), ('middle', 1, 3), ('late', 3, 5)]:
        trials['log_licks_'+name] = np.log1p([sum(((x >= lo) & (x < hi)).sum() for x in pair) for pair in lick_times])
    trials['lick_centroid'] = trials.later_lick_centroid_s
    trials['condition_id'] = trials.animal_response.astype(int)+2*trials.condition.eq('Reward').astype(int)
    return trials


def prepare(cfg):
    require_compute()
    torch.set_num_threads(cfg.cpu_threads)
    if not torch.cuda.is_available():
        raise RuntimeError('Frozen DUNL feature preparation requires the CUDA GPU')
    source, output = resolve(cfg.source), resolve(cfg.output)
    source_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(source_cfg.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Current filters differ from the selected DUNL cohort')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('DUNL cohort no longer passes current filters')
    splits = pd.read_csv(source/'trial_splits.csv')
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    digest = hashlib.sha256((model_hash+OmegaConf.to_yaml(cfg.unit_filters)).encode())
    for path in [Path(__file__), resolve('src/experiments/responses/dunl_event_timing.py'),
                 resolve('src/data/task.py'), resolve('src/models/dunl_response.py'),
                 source/'units.csv', source/'trial_splits.csv']:
        digest.update(path.read_bytes())
    for name in sorted(units.recording_file.unique()):
        path = resolve(cfg.recording_root)/(name+'.h5')
        digest.update(f'{name}:{path.stat().st_size}:{path.stat().st_mtime_ns}'.encode())
    fingerprint = digest.hexdigest()
    cache = resolve(cfg.cache)/fingerprint[:16]
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    fitted = torch.load(source/'model.pt', map_location='cpu', weights_only=False)
    np.testing.assert_array_equal(fitted['unit_ids'], units.global_unit_id)
    reference = load_reference(resolve(source_cfg.reference_root)/'model.py', source_cfg.reference_sha256)
    spec = fitted['spec']
    model_cfg = OmegaConf.merge(source_cfg, {'unrolling_steps': spec['steps']})
    model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], model_cfg, 'cuda')
    model.load_state_dict(fitted['state_dict'])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    background = np.asarray(fitted['background'], np.float32)
    edges = np.linspace(*cfg.window_s, round(np.diff(cfg.window_s)[0]/cfg.bin_size_s)+1)
    sessions, audit_rows = [], []
    started = time.monotonic()
    for name, local_units in units.groupby('recording_file', sort=True):
        local_units = local_units.sort_values('unit_index').reset_index(drop=True)
        path = cache/(name+'.npz')
        if path.exists():
            with np.load(path) as saved:
                if str(saved['fingerprint']) != fingerprint:
                    raise ValueError('Feature cache fingerprint mismatch')
                data = {key: saved[key] for key in ['contributions', 'predicted_counts', 'counts', 'log_gain', 'background']}
                np.testing.assert_array_equal(saved['unit_index'], local_units.unit_index)
            trials = pd.read_csv(path.with_suffix('.csv'))
            print(f'Loaded frozen features: {name}, {len(trials)} trials.', flush=True)
        else:
            trials, licks, counts, audit = load_session(name, local_units,
                splits[splits.recording_file.eq(name)], cfg, edges)
            trials = add_behavior(trials, licks, name, cfg)
            counts = counts.transpose(0, 2, 1).copy()
            n_trials, n_units, n_times = counts.shape
            local_background = background[local_units.unit_index]
            flat = counts.reshape(-1, n_times)
            contributions = np.empty((len(flat), spec['kernels'], n_times), np.float32)
            predicted = np.empty_like(flat, dtype=np.float32)
            error = 0.
            with torch.no_grad():
                for first in range(0, len(flat), cfg.inference_batch_size):
                    last = min(first+cfg.inference_batch_size, len(flat))
                    y = torch.as_tensor(flat[first:last, None], device='cuda', dtype=torch.float32)
                    b = torch.as_tensor(local_background[np.arange(first,last)%n_units, None], device='cuda')
                    log_rate, code = predict(model, y, torch.ones_like(y), b)
                    component = kernel_contributions(model, code)
                    baseline, _ = predict(model, y, torch.ones_like(y), b, background_only=True)
                    error = max(error, float((log_rate-(baseline+component.sum(1, keepdim=True)).clamp(-12, 5)).abs().max()))
                    contributions[first:last] = component.cpu().numpy()
                    predicted[first:last] = log_rate[:, 0].exp().cpu().numpy()
            if error > 1e-4 or not np.isfinite(contributions).all():
                raise ValueError('Frozen DUNL decomposition failed numerical verification')
            gain = counts.sum(-1)/np.maximum(local_background.sum(-1), 1e-5)[None]
            data = dict(contributions=contributions.reshape(n_trials, n_units, spec['kernels'], n_times),
                predicted_counts=predicted.reshape(counts.shape), counts=counts.astype(np.uint16),
                log_gain=np.log(np.maximum(gain, 1e-4)).astype(np.float32), background=local_background)
            np.savez_compressed(path, **data, fingerprint=fingerprint, model_sha256=model_hash,
                unit_index=local_units.unit_index.to_numpy())
            trials.to_csv(path.with_suffix('.csv'), index=False)
            audit.assign(recording_file=name).to_csv(path.with_name(name+'_audit.csv'), index=False)
            print(f'Prepared {name}: {n_units} units × {n_trials} trials; elapsed {(time.monotonic()-started)/60:.1f} min.', flush=True)
        if data['counts'].shape[:2] != (len(trials), len(local_units)):
            raise ValueError('Feature array and metadata shapes differ')
        sessions.append(dict(data, trials=trials, units=local_units, recording_file=name))
        audit_rows.append(dict(recording_file=name, units=len(local_units),
            **{s: int(trials.split.eq(s).sum()) for s in ['train', 'validation', 'test']}))
    cfg.resolved = dict(feature_fingerprint=fingerprint, feature_cache=str(cache), model_sha256=model_hash,
        feature_source='Frozen selected8 DUNL; full-trial inference; kernel contribution traces, log background and log trial gain',
        trial_selection='Original interleaved DUNL splits; valid responded reward/omission trials, matched choice lick, no subsequent cue inside window',
        pretraining='Frozen DUNL dictionary and backgrounds previously fitted on original train+validation; encoder will fit only original train',
        scope='Exploratory pilot on previously inspected data; full-trial embeddings are not prospective predictions',
        units=len(units), animals=int(units.animal.nunique()), recordings=len(sessions))
    OmegaConf.save(cfg, output/'config.yaml')
    pd.DataFrame(audit_rows).to_csv(output/'session_support.csv', index=False)
    units.to_csv(output/'units.csv', index=False)
    del model
    torch.cuda.empty_cache()
    return sessions, units
