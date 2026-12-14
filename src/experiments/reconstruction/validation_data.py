"""Distributed trial holdouts and normalization fitted on training trials only."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.recording import Recording
from src.experiments.reconstruction.pooled_data import CONDITIONS, response_masks, save_cached


def distributed_split(trials, cfg, data_cfg):
    times = trials.onset_s.to_numpy()
    if len(times) < 20 or np.any(np.diff(times) <= 0):
        raise ValueError('Validation requires ordered, distinct trial onsets')
    if not 0 < cfg.fraction < .5 or cfg.time_segments < 2 or cfg.candidates < 1:
        raise ValueError('Invalid distributed validation split configuration')
    segment = np.minimum(((times - times[0]) / (times[-1] - times[0]) * cfg.time_segments).astype(int),
                         cfg.time_segments - 1)
    groups = [np.flatnonzero(segment == i) for i in range(cfg.time_segments)]
    if any(len(rows) < 3 for rows in groups):
        raise ValueError('Too few trials in a time segment for distributed holdout')
    lengths = [max(1, round(len(rows) * cfg.fraction)) for rows in groups]
    condition = pd.Categorical(trials.condition, categories=CONDITIONS).codes
    if (condition < 0).any() or (np.bincount(condition, minlength=4) == 0).any():
        raise ValueError('All four choice/outcome conditions must exist')
    desired = np.bincount(condition, minlength=4) * (sum(lengths) / len(trials))
    rng = np.random.default_rng(cfg.seed)
    best_score, selected = np.inf, None
    for _ in range(cfg.candidates):
        held = np.zeros(len(trials), dtype=bool)
        for rows, size in zip(groups, lengths):
            start = rng.integers(len(rows) - size + 1)
            held[rows[start:start + size]] = True
        counts = np.bincount(condition[held], minlength=4)
        if (counts == 0).any() or (np.bincount(condition[~held], minlength=4) == 0).any():
            continue
        score = np.sum((counts - desired) ** 2 / desired)
        if score < best_score:
            best_score, selected = score, held
    if selected is None:
        raise ValueError('Could not represent every condition in both splits')
    # No raw spike interval used for training may overlap a validation interval.
    low = times + min(data_cfg.baseline_start_s, data_cfg.response_start_s)
    high = times + max(data_cfg.baseline_stop_s, data_cfg.response_stop_s)
    overlap = ((low[:, None] < high[selected]) & (high[:, None] > low[selected])).any(1)
    labels = np.full(len(trials), 'train', dtype=object)
    labels[selected] = 'validation'
    labels[overlap & ~selected] = 'purged'
    if any(not np.any((labels == 'train') & (condition == c)) for c in range(4)):
        raise ValueError('Purging removed a training condition')
    return labels, segment


def training_normalization(counts, baseline_counts, train, data_cfg):
    exposure = data_cfg.baseline_stop_s - data_cfg.baseline_start_s
    prior = baseline_counts[train].mean(0) / exposure
    baseline = (baseline_counts + data_cfg.baseline_prior_s * prior) / (exposure + data_cfg.baseline_prior_s)
    factor = round(data_cfg.response_bin_s / data_cfg.bin_size_s)
    rates = counts.reshape(*counts.shape[:2], -1, factor).sum(-1) / data_cfg.response_bin_s
    delta = rates - baseline[..., None]
    scale = np.maximum(np.sqrt(np.mean(delta[train] ** 2, axis=(0, 2))), data_cfg.scale_floor_hz)
    return baseline.astype(np.float32), scale.astype(np.float32), (delta / scale[None, :, None]).astype(np.float32)


def prepare_validation(cfg, records, output, source):
    """Replace inherited full-data statistics using raw baseline counts."""
    key, record = next(iter(records.items()))
    trials, units = record['trials'].copy(), record['units'].copy()
    labels, segments = distributed_split(trials, cfg.validation, cfg.data)
    train = labels == 'train'
    inventory = pd.read_csv(source / 'recordings.csv').set_index('session')
    with Recording(Path(inventory.loc[key, 'source_path'])) as recording:
        if recording.identity != inventory.loc[key, 'source_identity']:
            raise ValueError('Raw source identity differs from prepared spike windows')
        origin = float(recording.info['origin_s'])
        anchors = trials.onset_s.to_numpy()
        baseline_counts = np.empty(record['baseline'].shape, dtype=np.float32)
        for column, unit in enumerate(units.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row)) - origin
            edges = anchors[:, None] + [cfg.data.baseline_start_s, cfg.data.baseline_stop_s]
            baseline_counts[:, column] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=-1).ravel()
    baseline, scale, targets = training_normalization(record['counts'].numpy(), baseline_counts, train, cfg.data)
    trials['split'], trials['time_segment'] = labels, segments
    units['scale_hz'], units['mean_baseline_hz'] = scale, baseline[train].mean(0)
    record.update(trials=trials, units=units, baseline=torch.from_numpy(baseline),
                  scale=torch.from_numpy(scale), targets=torch.from_numpy(targets))
    trials.to_csv(record['directory'] / 'trials.csv', index=False)
    units.to_csv(record['directory'] / 'units.csv', index=False)
    save_cached(record, output / 'cache' / f'{key}.npz')
    manifest = trials[['stored_trial_index', 'onset_s', 'condition', 'split', 'time_segment']].copy()
    manifest['recording_minute'] = manifest.onset_s / 60
    manifest.to_csv(output / 'trial_split.csv', index=False)
    manifest.groupby(['time_segment', 'split', 'condition']).size().rename('trials').to_csv(output / 'split_counts.csv')
    print('Distributed split: ' + str(manifest.split.value_counts().to_dict()), flush=True)
    print(pd.crosstab(manifest.condition, manifest.split).to_string(), flush=True)


def validation_records(record, cfg):
    """Subset every trial tensor; share only training-derived reference statistics."""
    train = record['trials'].split.eq('train').to_numpy()
    targets = record['targets'][train].numpy()
    counts = record['counts'][train].sum(-1).numpy()
    total = counts.sum(0)
    concentrated = np.sort(counts, axis=0)[-int(np.ceil(len(counts) * .1)):].sum(0)
    concentration = np.divide(concentrated, total, out=np.full_like(total, np.nan), where=total > 0)
    rare = concentration >= np.nanquantile(concentration, .75)
    references = dict(reference_mean=targets.mean(0),
                      reference_shape_mean=(targets - targets.mean(-1, keepdims=True)).mean(0),
                      reference_rate_mean=targets.mean(-1).mean(0),
                      top10_trial_spike_fraction=concentration, infrequent_response_group=rare)
    masks = record.get('diagnostic_mask')
    if masks is None:
        masks = response_masks(record['targets'].shape, cfg.masking.fraction, cfg.masking.block_bins, cfg.seed + 10000)
    freq = record['trials'].loc[train, 'condition'].value_counts()
    weights = record['trials'].condition.map(train.sum() / (len(freq) * freq)).to_numpy(dtype=np.float32)
    result = {}
    for split in ('train', 'validation'):
        rows = np.flatnonzero(record['trials'].split.eq(split))
        subset = dict(record, **references)
        for name in ('counts', 'baseline', 'targets', 'events'):
            subset[name] = record[name][rows]
        subset['weights'] = torch.from_numpy(weights[rows])
        subset['diagnostic_mask'] = masks[rows]
        subset['trials'] = record['trials'].iloc[rows].reset_index(drop=True)
        result[split] = subset
    return result
