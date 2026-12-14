"""Exact cue-aligned counts and chronological splits with overlapping support purged."""
import numpy as np
import pandas as pd

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.experiments.responses.session_go_cue_psth import cue_trial_windows


def split_trials(cues, support, train_fraction, validation_fraction):
    if len(cues) < 15 or np.any(np.diff(cues) <= 0):
        raise ValueError('Need at least 15 ordered, distinct cue times')
    cuts = [int(len(cues)*train_fraction), int(len(cues)*(train_fraction+validation_fraction))]
    boundaries = np.array([(cues[i-1]+cues[i])/2 for i in cuts])
    assignment = np.searchsorted(boundaries, cues)
    split = np.array(['train', 'validation', 'test'])[assignment].astype('U10')
    for boundary in boundaries:
        split[(cues+support[0] < boundary) & (cues+support[1] > boundary)] = 'purged'
    for name in ['train', 'validation', 'test']:
        if np.sum(split == name) < 3:
            raise ValueError(f'Insufficient {name} trials after overlap purging')
    return split


def collect_trials(cfg):
    dt = float(cfg.bin_size_s)
    bounds = np.asarray(cfg.window_s, float)
    baseline = np.asarray(cfg.baseline_window_s, float)
    if (not np.isfinite(np.r_[bounds, baseline, dt]).all() or dt <= 0
            or bounds[1] <= bounds[0] or baseline[1] <= baseline[0]
            or baseline[1] > bounds[0]):
        raise ValueError('Need ordered, nonoverlapping baseline and response windows')
    n_bins = round(np.diff(bounds).item()/dt)
    if not np.isclose(n_bins*dt, np.diff(bounds).item()):
        raise ValueError('Response window must contain an integer number of bins')
    edges = np.linspace(*bounds, n_bins+1)
    support = [min(baseline[0], bounds[0]), max(baseline[1], bounds[1])]
    sessions, tables, summaries = [], [], []
    unit_offset = 0
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, unit_filters=cfg.unit_filters)
            if units.empty:
                continue
            if not units.label.isin(['D1', 'D2', 'Unlabeled']).all():
                raise ValueError('Unexpected cell-type labels')
            trials, _ = cue_trial_windows(recording, np.asarray(support))
            trials = trials.reset_index(drop=True)
            cues = trials.goCue_start_time.to_numpy(float)
            split = split_trials(cues, support, cfg.train_fraction, cfg.validation_fraction)
            counts = np.empty((len(units), len(trials), n_bins), dtype=np.uint16)
            baselines = np.empty((len(units), len(trials)), dtype=np.float32)
            absolute_edges = cues[:, None]+edges
            for i, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                    raise ValueError('Invalid source spike times')
                local = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
                expected = np.diff(np.searchsorted(spikes, absolute_edges[:, [0, -1]], side='left'), axis=1).ravel()
                np.testing.assert_array_equal(local.sum(axis=1), expected)
                if local.max() > np.iinfo(np.uint16).max:
                    raise ValueError('Spike count exceeds storage range')
                counts[i] = local
                baselines[i] = np.diff(np.searchsorted(spikes, cues[:, None]+baseline,
                                                       side='left'), axis=1).ravel()/np.diff(baseline).item()
            units = units.copy()
            units['unit_index'] = np.arange(len(units))+unit_offset
            units['recording_file'] = path.stem
            sessions.append(dict(counts=counts, baseline_hz=baselines, trials=trials,
                                 split=split, units=units, indices=units.unit_index.to_numpy()))
            tables.append(units)
            unit_offset += len(units)
            summaries.append(dict(recording=path.stem, source_identity=recording.identity,
                                  units=len(units), source_trials=len(recording.trials),
                                  included_trials=len(trials),
                                  **{name: int(np.sum(split == name)) for name in
                                     ['train', 'validation', 'test', 'purged']}))
            print(f'{path.stem}: {len(units)} units; '+
                  ', '.join(f'{name}={summaries[-1][name]}' for name in
                            ['train', 'validation', 'test', 'purged']), flush=True)
    if not tables:
        raise ValueError('No eligible recordings')
    units = pd.concat(tables, ignore_index=True)
    if units.global_unit_id.duplicated().any():
        raise ValueError('Duplicate unit identities')
    return sessions, units, pd.DataFrame(summaries), edges
