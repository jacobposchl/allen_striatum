"""Descriptive within-unit rate differences relative to the behavioral session."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.recording import Recording


def run(output, all_units=False):
    cfg = OmegaConf.load(output / 'config.yaml')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    selected = tests.loc[tests.test.isin(['pre_action', 'post_outcome'])]
    if not all_units:
        selected = selected.loc[selected.supported]
    suffix = '_all_units' if all_units else ''
    rows = []
    for recording_name, selected_session in selected.groupby('recording'):
        folder = output / 'cache' / recording_name
        units = pd.read_csv(folder / 'units.csv').set_index('global_unit_id')
        trials = pd.read_csv(folder / 'trials.csv')
        trials = trials.loc[trials.neural_eligible].reset_index(drop=True)
        with np.load(folder / 'responses.npz') as arrays:
            np.testing.assert_array_equal(trials.stored_trial_index, arrays['stored_trial_index'])
            positions = {unit_id: i for i, unit_id in enumerate(arrays['unit_id'])}
            pre = arrays['pre_counts'].sum(axis=2)
            post = arrays['post_counts'].sum(axis=2)
        with Recording(str(cfg.recording_root) + '/' + recording_name + '.h5') as recording:
            bounds = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
            duration = np.diff(bounds, axis=1).sum()
            if duration <= 0:
                raise ValueError('No observed behavioral-session exposure')
            for unit_id, assignments in selected_session.groupby('global_unit_id'):
                unit = units.loc[unit_id]
                if pd.isna(unit.drift_ptp) or unit.decoder_label not in ['sua', 'mua']:
                    raise ValueError('Unexpected unit inclusion')
                spikes = recording.spikes(int(unit.source_unit_row))
                session_count = np.diff(np.searchsorted(spikes, bounds, side='left'), axis=1).sum()
                baseline = session_count / duration
                index = positions[unit.id]
                for assignment in assignments.itertuples():
                    action = assignment.test == 'pre_action'
                    window = cfg.pre_window_s if action else cfg.post_window_s
                    interval_duration = float(window[1] - window[0])
                    counts = pre[:, index] if action else post[:, index]
                    conditions = [('Left', trials.animal_response.eq(0)),
                                  ('Right', trials.animal_response.eq(1))] if action else [
                                      ('Reward', trials.rewarded.eq(1)), ('Omission', trials.rewarded.eq(0))]
                    row = dict(global_unit_id=unit_id, unit_id=unit.id, session=assignment.session,
                               test=assignment.test, region=unit.ccf_acronym, label=unit.label,
                               sorting=unit.decoder_label, session_mean_hz=baseline,
                               session_duration_s=duration, session_spike_count=int(session_count),
                               window_start_s=float(window[0]), window_stop_s=float(window[1]))
                    for axis, (condition, mask) in zip(['x', 'y'], conditions):
                        if not mask.any():
                            raise ValueError(f'No {condition} trials for {unit_id}')
                        rate = counts[mask].mean() / interval_duration
                        row.update({axis + '_condition': condition, axis + '_trials': int(mask.sum()),
                                    axis + '_rate_hz': rate, axis + '_change_hz': rate - baseline})
                    # Subtracting the same baseline must preserve the condition contrast.
                    np.testing.assert_allclose(row['y_change_hz'] - row['x_change_hz'],
                                               row['y_rate_hz'] - row['x_rate_hz'], atol=1e-12)
                    rows.append(row)
    data = pd.DataFrame(rows)
    if data.duplicated(['global_unit_id', 'test']).any() or len(data) != len(selected):
        raise ValueError('Incorrect plotted unit membership')
    data.to_csv(output / f'condition_rate_changes{suffix}.csv', index=False)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    for test, name, title in [
        ('pre_action', 'action', '−0.55 to −0.05 s before choice'),
        ('post_outcome', 'outcome', '+0.05 to +1.05 s after outcome'),
    ]:
        part = data.loc[data.test.eq(test)]
        points = part[['x_change_hz', 'y_change_hz']].to_numpy()
        low, high = min(0., points.min()), max(0., points.max())
        padding = max((high - low) * .1, .5)
        limits = (low - padding, high + padding)
        fig, ax = plt.subplots(figsize=(7, 7), layout='constrained')
        ax.plot(limits, limits, color='#aaaaaa', ls='--', lw=1, zorder=0)
        ax.axhline(0, color='#bbbbbb', lw=.9, zorder=0)
        ax.axvline(0, color='#bbbbbb', lw=.9, zorder=0)
        for label, display, color in [('D1', 'D1', '#c77936'), ('D2', 'D2', '#4081b4'),
                                       ('Unlabeled', 'Untagged', '#969faa')]:
            group = part.loc[part.label.eq(label)]
            untagged = label == 'Unlabeled'
            ax.scatter(group.x_change_hz, group.y_change_hz,
                       s=30 if all_units and untagged else 65, color=color,
                       edgecolor='white', linewidth=.4,
                       alpha=.45 if all_units and untagged else .85,
                       zorder=2 if untagged else 3,
                       label=f'{display} (n={len(group)})')
        ax.legend(frameon=False, loc='upper left', fontsize=10)
        ax.set(xlim=limits, ylim=limits, aspect='equal',
               xlabel=f'{part.x_condition.iloc[0]} trials: Δ firing rate (Hz)',
               ylabel=f'{part.y_condition.iloc[0]} trials: Δ firing rate (Hz)',
               title=(f'All tested units · {name} window (n={len(part)})' if all_units else
                      f'{name.capitalize()}-associated units (n={len(part)})') + f'\n{title}')
        ax.grid(alpha=.12)
        fig.savefig(output / f'{name}_condition_rate_changes{suffix}.png', dpi=180)
        plt.close(fig)
        print(name, 'n=', len(part), 'median changes:',
              part[['x_change_hz', 'y_change_hz']].median().to_dict())
    print('Session means use all observed behavioral-session time, including intertrial periods.')
