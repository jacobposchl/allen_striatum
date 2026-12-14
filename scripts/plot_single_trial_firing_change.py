"""Plot row-standardized single-trial responses for the most active half of neurons."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.data.recording import Recording
from src.experiments.reconstruction.local_response_validation_plots import plot_single_trial_firing_change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs'))
    parser.add_argument('--trial', type=int, help='One-based chronological trial number; default is nearest recording midpoint.')
    args = parser.parse_args()
    source = args.source
    output = source / 'local_response_validation'
    trials = pd.read_csv(source / 'recordings/2024-12-10/trials.csv')
    units = pd.read_csv(source / 'recordings/2024-12-10/units.csv')
    if not trials.onset_s.is_monotonic_increasing:
        raise ValueError('Expected chronological cached trials.')
    index = int(np.argmin(abs(trials.onset_s - (trials.onset_s.min() + trials.onset_s.max()) / 2))) if args.trial is None else args.trial - 1
    if not 0 <= index < len(trials):
        raise ValueError(f'Trial must be between 1 and {len(trials)}.')
    trial = trials.iloc[index]
    inventory = pd.read_csv(source / 'recordings.csv').set_index('session').loc['2024-12-10']
    fine_edges = np.linspace(-.5, 3, 176)
    baseline = np.empty(len(units))
    raw_counts = np.empty((len(units), 175), dtype=int)
    with Recording(Path(inventory.source_path)) as recording:
        if recording.identity != inventory.source_identity:
            raise ValueError('Recording identity differs from the trained data.')
        anchor = float(recording.info['origin_s']) + trial.onset_s
        for column, unit in enumerate(units.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row))
            baseline[column] = np.diff(np.searchsorted(spikes, anchor + np.array([-2., -.5]), side='left'))[0] / 1.5
            raw_counts[column] = np.diff(np.searchsorted(spikes, anchor + fine_edges, side='left'))
    with np.load(source / 'cache/2024-12-10.npz') as cache:
        if not np.array_equal(raw_counts, cache['counts'][index]):
            raise ValueError('Raw trial counts differ from cached model inputs.')
    changes = raw_counts.reshape(len(units), 35, 5).sum(-1) / .1 - baseline[:, None]
    assert np.isfinite(changes).all()
    spike_counts = raw_counts.sum(axis=1)
    path, order = plot_single_trial_firing_change(SimpleNamespace(dpi=170), output, index+1, spike_counts, changes)
    assert len(np.unique(order)) == len(units) // 2
    assert spike_counts[order].min() >= np.delete(spike_counts, order).max()
    rows = units.iloc[order][['id']].copy()
    rows.insert(0, 'display_rank', np.arange(1, len(order) + 1))
    rows['trial_spike_count'] = spike_counts[order]
    rows.to_csv(path.with_suffix('.csv'), index=False)
    print(f'Showing {len(order)} neurons; minimum included spike count: {spike_counts[order].min()}.')
    print(f'Trial {index+1}; stored index {int(trial.stored_trial_index)}; {trial.condition}; {trial.onset_s / 60:.3f} min. Raw counts match cached inputs.')
    print(path.resolve())


if __name__ == '__main__':
    main()
