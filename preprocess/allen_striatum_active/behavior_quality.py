"""Add behavior-only ISI quality annotations without changing source unit metadata."""
from datetime import datetime, timezone
import json

import numpy as np

from src.data.intervals import intersect, merge


def compute_behavior_quality(file, isi_threshold_s=.0015, ratio_cutoff=.5,
                             presence_cutoff=.8, amplitude_cutoff=.1):
    if not all(np.isfinite(x) and x > 0 for x in
               [isi_threshold_s, ratio_cutoff, presence_cutoff, amplitude_cutoff]):
        raise ValueError('Quality thresholds must be positive and finite')
    windows = None
    for name in ['intervals/behavior', 'intervals/recording', 'spikes/domain']:
        group = file[name]
        bounds = merge(np.column_stack([group['start'][:], group['end'][:]]))
        windows = bounds if windows is None else intersect(windows, bounds)
    duration = float(np.diff(windows, axis=1).sum())
    units = file['units']
    count = len(units['id'])
    offsets = file['spike_index/offsets'][:]
    timestamps = file['spike_index/timestamps']
    if len(offsets) != count+1 or np.any(np.diff(offsets) < 0) or offsets[-1] != len(timestamps):
        raise ValueError('Invalid per-unit spike index')
    ratio = np.full(count, np.nan)
    spike_count = np.zeros(count, dtype=np.int64)
    interval_count = np.zeros(count, dtype=np.int64)
    violations = np.zeros(count, dtype=np.int64)
    for row in range(count):
        spikes = np.asarray(timestamps[int(offsets[row]):int(offsets[row+1])], dtype=float)
        if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
            raise ValueError(f'Invalid spike times for unit row {row}')
        for start, end in windows:
            low, high = np.searchsorted(spikes, [start, end], side='left')
            spike_count[row] += high-low
            interval_count[row] += max(high-low-1, 0)
            violations[row] += np.count_nonzero(np.diff(spikes[low:high]) < isi_threshold_s)
        if interval_count[row] > 0 and duration > 0:
            ratio[row] = violations[row]*duration/(2*isi_threshold_s*spike_count[row]**2)
    presence = np.asarray(units['presence_ratio'][:], dtype=float)
    amplitude = np.asarray(units['amplitude_cutoff'][:], dtype=float)
    valid = np.isfinite(ratio) & np.isfinite(presence) & np.isfinite(amplitude)
    qc = valid & (ratio < ratio_cutoff) & (presence > presence_cutoff) & (amplitude < amplitude_cutoff)
    metadata = dict(annotation_version='1', domain='behavior',
                    intervals_json=json.dumps(windows.tolist()), duration_s=duration,
                    isi_threshold_s=isi_threshold_s, min_isi_s=0., ratio_cutoff=ratio_cutoff,
                    presence_cutoff=presence_cutoff, amplitude_cutoff=amplitude_cutoff,
                    interval_convention='[start, end); consecutive ISIs within continuous intervals only',
                    ratio_formula='n_violations * duration_s / (2 * isi_threshold_s * n_spikes**2)',
                    missing_policy='No measurable ISIs: ratio NaN. Any missing QC input: QC False.',
                    qc_definition=f'isi_violations_ratio_behavior < {ratio_cutoff:g} AND '
                                  f'presence_ratio > {presence_cutoff:g} AND amplitude_cutoff < {amplitude_cutoff:g}',
                    presence_and_amplitude_domain='original source metrics, not recomputed')
    return dict(isi_violations_ratio_behavior=ratio, default_qc_behavior=qc,
                spike_count=spike_count, interval_count=interval_count,
                violations=violations, metadata=metadata)


def write_behavior_quality(file, values):
    """Add two datasets; matching reruns are safe, conflicting annotations are refused."""
    names = ['isi_violations_ratio_behavior', 'default_qc_behavior']
    group = file['quality']
    for name in names:
        if name in group:
            if not np.array_equal(group[name][:], values[name], equal_nan=True):
                raise ValueError(f'Existing {name} differs; refusing to overwrite')
            if any(group[name].attrs.get(k) != v for k, v in values['metadata'].items()):
                raise ValueError(f'Existing {name} metadata differs; refusing to overwrite')
    created = []
    try:
        for name in names:
            if name not in group:
                dataset = group.create_dataset(name, data=values[name])
                created.append(name)
                dataset.attrs.update(values['metadata'])
                dataset.attrs['created_utc'] = datetime.now(timezone.utc).isoformat()
        file.flush()
        for name in names:
            np.testing.assert_equal(group[name][:], values[name])
    except BaseException:
        for name in created:
            del group[name]
        file.flush()
        raise
    return len(created)
