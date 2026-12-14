"""Five-recording bout windows, baseline estimates, and reproducible masking."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.recording import Recording
from src.data.task import audit_trials, selected_units


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def response_masks(shape, fraction, block_bins, seed):
    rng = np.random.default_rng(seed)
    groups = (shape[-1] + block_bins - 1) // block_bins
    hidden = np.repeat(rng.random((*shape[:-1], groups)) < fraction, block_bins, axis=-1)[..., :shape[-1]]
    flat = hidden.reshape(-1, shape[-1])
    flat[~flat.any(-1), 0] = True
    flat[flat.all(-1), -1] = False
    return torch.from_numpy(hidden)


def filter_cached_neurons(record, cfg):
    """Filter every neuron axis while retaining the original diagnostic bins."""
    units = record['units']
    keep = np.ones(len(units), dtype=bool)
    if cfg.unit_filter.get('finite_drift_ptp', False):
        keep &= np.isfinite(units.drift_ptp.to_numpy(float))
    if cfg.unit_filter.get('default_qc', False):
        keep &= units.default_qc.astype('string').str.strip().str.lower().isin(['true', '1', '1.0']).to_numpy()
    if keep.sum() < 3:
        raise ValueError('Neuron QC leaves fewer than three neurons')
    if not units.id.is_unique:
        raise ValueError('Cached neuron identities must be unique')
    audit = units[['id', 'ccf_acronym', 'drift_ptp', 'default_qc']].copy()
    audit['retained'] = keep
    if 'diagnostic_mask' not in record:
        record['diagnostic_mask'] = response_masks(record['targets'].shape,
            cfg.masking.fraction, cfg.masking.block_bins, cfg.seed + 10000)
    for name in ('counts', 'baseline', 'targets', 'diagnostic_mask'):
        record[name] = record[name][:, keep]
    record['scale'] = record['scale'][keep]
    record['units'] = units.loc[keep].reset_index(drop=True)
    print(f'Neuron QC: retained {keep.sum()}/{len(keep)} neurons', flush=True)
    return audit


def save_cached(record, path):
    arrays = dict(counts=record['counts'].numpy().astype(np.uint16),
                  baseline_hz=record['baseline'].numpy(), scale_hz=record['scale'].numpy(),
                  events=record['events'].numpy().astype(np.uint8))
    if 'diagnostic_mask' in record:
        arrays['diagnostic_mask'] = record['diagnostic_mask'].numpy()
    np.savez_compressed(path, **arrays)


def load_cached(cfg, output):
    """Reuse the exact trial selection and normalization from the original run."""
    records = {}
    factor = round(cfg.data.response_bin_s / cfg.data.bin_size_s)
    for selection in cfg.data.recordings:
        key = str(selection.date)
        directory = output / 'recordings' / key
        trials = pd.read_csv(directory / 'trials.csv')
        units = pd.read_csv(directory / 'units.csv')
        with np.load(output / 'cache' / f'{key}.npz') as cached:
            counts = cached['counts'].astype(np.float32)
            baseline, scale = cached['baseline_hz'], cached['scale_hz']
            events = cached['events'].astype(np.float32)
            diagnostic_mask = cached['diagnostic_mask'] if 'diagnostic_mask' in cached else None
        if counts.shape[:2] != (len(trials), len(units)):
            raise ValueError(f'Cached counts and trial/unit tables disagree for {key}')
        rates = counts.reshape(len(trials), len(units), -1, factor).sum(-1) / cfg.data.response_bin_s
        targets = (rates - baseline[..., None]) / scale[None, :, None]
        freq = trials.condition.value_counts()
        weights = trials.condition.map(len(trials) / (len(freq) * freq)).to_numpy(dtype=np.float32)
        records[key] = dict(counts=torch.from_numpy(counts), baseline=torch.from_numpy(baseline),
                            scale=torch.from_numpy(scale), events=torch.from_numpy(events),
                            targets=torch.from_numpy(targets), weights=torch.from_numpy(weights),
                            trials=trials, units=units, directory=directory)
        if diagnostic_mask is not None:
            if diagnostic_mask.dtype != np.bool_ or diagnostic_mask.shape != targets.shape:
                raise ValueError(f'Cached diagnostic mask does not match responses for {key}')
            records[key]['diagnostic_mask'] = torch.from_numpy(diagnostic_mask)
        print(f'Reused {key}: {len(units)} neurons, {len(trials)} trials', flush=True)
    return records


def prepare(cfg, output):
    records, inventory = {}, []
    dt = float(cfg.data.bin_size_s)
    factor = round(cfg.data.response_bin_s / dt)
    edges = np.arange(round((cfg.data.response_stop_s - cfg.data.response_start_s) / dt) + 1) * dt + cfg.data.response_start_s
    base_start, base_stop = float(cfg.data.baseline_start_s), float(cfg.data.baseline_stop_s)
    exposure = base_stop - base_start
    for number, selection in enumerate(cfg.data.recordings):
        files = list(Path(cfg.data.root).glob(f'*_{selection.date}_*_experiment1_recording*.h5'))
        if len(files) != 1:
            raise ValueError(f'Expected one recording for {selection.date}, found {len(files)}')
        path = files[0]
        directory = output / 'recordings' / str(selection.date)
        directory.mkdir(parents=True)
        with Recording(path) as recording:
            _, units = selected_units(recording, cfg.data.regions, cfg.data.sorting,
                                      allow_missing_anatomy=bool(selection.allow_missing_anatomy))
            if cfg.data.get('require_drift_ptp', False):
                units = units.loc[units.drift_ptp.notna()].reset_index(drop=True)
            if len(units) < 3:
                raise ValueError(f'Insufficient selected neurons: {path.name}')
            units['ccf_acronym'] = units.ccf_acronym.fillna('Unknown').replace({'': 'Unknown'})
            trials, info = audit_trials(recording, allow_no_opto=True)
            origin = float(recording.info['origin_s'])
            bounds = recording.intervals('behavior') - origin
            contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
            starts = np.flatnonzero(np.r_[True, np.diff(contacts) > cfg.data.bout_gap_s])
            ends = np.r_[starts[1:] - 1, len(contacts) - 1]
            onsets, offsets = contacts[starts], contacts[ends]
            chosen, audit = [], []
            for row in trials.itertuples():
                reason, bout = '', -1
                if not row.usable or row.animal_response not in (0, 1):
                    reason = 'task_audit_or_no_choice'
                else:
                    bout = int(np.searchsorted(onsets, row.goCue_start_time))
                    if bout == len(onsets) or onsets[bout] >= row.stop_time:
                        reason = 'no_postcue_bout'
                    else:
                        start, stop = onsets[bout], offsets[bout]
                        covered = any(start + base_start >= low and
                                      max(start + edges[-1], stop + cfg.data.bout_gap_s) <= min(high, info['opto_start_s'] - 3)
                                      for low, high in bounds)
                        if not covered:
                            reason = 'incomplete_baseline_response_or_bout_coverage'
                audit.append(dict(trial_index=row.stored_trial_index, status=reason or 'included'))
                if not reason:
                    item = trials.loc[row.Index].to_dict()
                    item.update(onset_s=float(onsets[bout]), offset_s=float(offsets[bout]),
                                bout_duration_s=float(offsets[bout] - onsets[bout]),
                                condition=('left' if row.animal_response == 0 else 'right') +
                                          ('_reward' if row.rewarded else '_omission'))
                    chosen.append(item)
            table = pd.DataFrame(chosen).sort_values('onset_s').reset_index(drop=True)
            if len(table) < cfg.batch_size or table.onset_s.duplicated().any():
                raise ValueError('Insufficient or duplicate bout-aligned trials')
            anchors = table.onset_s.to_numpy()
            counts = np.empty((len(table), len(units), len(edges) - 1), dtype=np.float32)
            base_counts = np.empty((len(table), len(units)), dtype=np.float32)
            for index, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row)) - origin
                counts[:, index] = np.diff(np.searchsorted(spikes, anchors[:, None] + edges, side='left'), axis=-1)
                base_counts[:, index] = np.diff(np.searchsorted(spikes, anchors[:, None] + [base_start, base_stop], side='left'), axis=-1).ravel()
            prior = base_counts.mean(0) / exposure
            baseline = (base_counts + float(cfg.data.baseline_prior_s) * prior) / (exposure + float(cfg.data.baseline_prior_s))
            rates = counts.reshape(len(table), len(units), -1, factor).sum(-1) / cfg.data.response_bin_s
            delta = rates - baseline[..., None]
            scale = np.maximum(np.sqrt(np.mean(delta ** 2, axis=(0, 2))), cfg.data.scale_floor_hz)
            targets = delta / scale[None, :, None]
            events = np.zeros((len(table), 2, len(edges) - 1), dtype=np.float32)
            for index, anchor in enumerate(anchors):
                for channel, values in enumerate((onsets, offsets)):
                    relative = values - anchor
                    relative = relative[(relative >= edges[0]) & (relative < edges[-1])]
                    events[index, channel] = (np.histogram(relative, bins=edges)[0] > 0).astype(np.float32)
            source_identity = recording.identity
        table['trial_row'] = np.arange(len(table))
        table['condition_trial'] = table.groupby('condition').cumcount() + 1
        freq = table.condition.value_counts()
        weights = table.condition.map(len(table) / (len(freq) * freq)).to_numpy(dtype=np.float32)
        units['scale_hz'], units['mean_baseline_hz'] = scale, baseline.mean(0)
        units.to_csv(directory / 'units.csv', index=False)
        table.to_csv(directory / 'trials.csv', index=False)
        pd.DataFrame(audit).to_csv(directory / 'trial_selection.csv', index=False)
        key = str(selection.date)
        cache = output / 'cache' / f'{key}.npz'
        np.savez_compressed(cache, counts=counts.astype(np.uint16), baseline_hz=baseline,
                            scale_hz=scale, events=events.astype(np.uint8))
        records[key] = dict(counts=torch.from_numpy(counts), baseline=torch.from_numpy(baseline),
                            scale=torch.from_numpy(scale), events=torch.from_numpy(events),
                            targets=torch.from_numpy(targets), weights=torch.from_numpy(weights),
                            trials=table, units=units, directory=directory)
        inventory.append(dict(session=key, recording_id=path.stem, source_path=str(path),
                              source_identity=source_identity, units=len(units), trials=len(table),
                              excluded_trials=len(audit) - len(table),
                              unknown_anatomy=int((~units.anatomy_available).sum()),
                              overlapping_response_windows=int((np.diff(anchors) < edges[-1] - edges[0]).sum())))
        print(f'Prepared {key}: {len(units)} neurons, {len(table)} trials; conditions {freq.to_dict()}', flush=True)
    pd.DataFrame(inventory).to_csv(output / 'recordings.csv', index=False)
    return records
