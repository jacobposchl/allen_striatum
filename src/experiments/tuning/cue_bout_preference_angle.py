"""Continuous two-interval preference and spike-derived response shapes along it."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording

OUTCOMES = ['reward', 'omission']
RANGE_NAMES = ['Low', 'Middle', 'High']
RANGE_COLORS = ['#3478b8', '#888888', '#d65045']


def preference_angle(rates):
    """Degrees of atan2(bout rate, pre-bout rate); silence has no angle.

    The last axis contains pre-bout and during-bout rates. Missing exposure
    remains missing. Multiplying both rates by the same factor preserves angle.
    """
    rates = np.asarray(rates, dtype=float)
    if rates.ndim < 1 or rates.shape[-1] != 2 or np.any(rates < 0) or np.isinf(rates).any():
        raise ValueError('Expected pairs of nonnegative firing rates or missing values')
    valid = np.isfinite(rates).all(axis=-1) & (rates > 0).any(axis=-1)
    return np.where(valid, np.degrees(np.arctan2(rates[..., 1], rates[..., 0])), np.nan)


def angle_ranges(angles):
    """Display thirds of one neuron's observed angle distribution, outcomes pooled.

    Equal angles stay together; ties can produce unequal or empty groups. This
    provides display slices of a continuum, not inferred cluster assignments.
    """
    angles = np.asarray(angles, dtype=float)
    valid = np.isfinite(angles)
    if not valid.any():
        raise ValueError('No defined trial angles for this neuron')
    cutoffs = np.quantile(angles[valid], [1/3, 2/3])
    groups = np.full(angles.shape, -1, dtype=int)
    groups[valid] = np.searchsorted(cutoffs, angles[valid], side='left')
    return groups, cutoffs


def plot_trajectories(units, tables, window, output):
    fig, axes = plt.subplots(len(units), 2, figsize=(14, 2.7*len(units)+1.6), squeeze=False)
    for row, unit in enumerate(units.itertuples(index=False)):
        for col, outcome in enumerate(OUTCOMES):
            ax = axes[row, col]
            part = tables[unit.unit_id].loc[lambda t: t.outcome.eq(outcome)]
            finite = part.angle_deg.notna()
            ax.scatter(part.outcome_trial[finite], part.angle_deg[finite],
                              c=part.angle_deg[finite], cmap='coolwarm', vmin=0, vmax=90,
                              s=13, alpha=.7, edgecolors='none', zorder=3)
            ax.plot(part.outcome_trial, part.pooled_angle_deg, color='#202020', lw=1.4,
                    label=f'{window}-trial pooled angle', zorder=4)
            silent = part.status.eq('silent')
            invalid = part.status.eq('invalid_interval')
            ax.scatter(part.outcome_trial[silent], np.full(silent.sum(), -6.),
                       color='#888888', marker='|', s=25)
            ax.scatter(part.outcome_trial[invalid], np.full(invalid.sum(), -6.),
                       color='#888888', marker='x', s=14)
            ax.axhline(45, color='#777777', ls='--', lw=.7)
            ax.set(ylim=(-10, 94), xlim=(.5, len(part)+.5), yticks=[0, 45, 90],
                   ylabel='Preference angle (°)')
            ax.set_title(f'Neuron {unit.unit_id} · {unit.region} · {unit.cell_type} — {outcome.upper()}',
                         fontsize=12, loc='left')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.15)
            ax.text(.98, .03, f'{finite.sum()} defined · {silent.sum()} silent · {invalid.sum()} invalid',
                    transform=ax.transAxes, ha='right', fontsize=8,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
            if row == 0:
                ax.legend(loc='upper right', fontsize=9, frameon=False)
    fig.suptitle('Continuous pre-bout → during-bout preference', fontsize=23, y=.98)
    fig.text(.5, .946, '0°: pre-bout only · 45°: equal rates · 90°: during-bout only',
             ha='center', fontsize=13)
    fig.text(.5, .922, f'Dots: individual trials · Black: angle of rates pooled over {window} same-outcome trials',
             ha='center', fontsize=11)
    fig.supxlabel('Chronological trial within outcome', y=.045, fontsize=15)
    fig.text(.5, .018, 'Angle = atan2(during-bout firing rate, pre-bout firing rate). '
             'Gray marks below the axis: silence (|) or unavailable interval (×).\n'
             'Silence is not assigned 0° or 45°. No clustering is used.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.97, top=.885, bottom=.085, hspace=.42, wspace=.20)
    path = output/'preference_angle_trials.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def plot_responses(cfg, source_cfg, units, tables, output):
    start, stop = float(cfg.response_start_s), float(cfg.response_stop_s)
    dt, sigma = float(cfg.response_bin_s), float(cfg.response_smooth_sigma_s)
    if not np.isfinite([start, stop, dt, sigma]).all() or stop <= start or dt <= 0 or sigma < 0:
        raise ValueError('Invalid response window, bin width, or smoothing')
    n_bins = round((stop-start)/dt)
    if not np.isclose(n_bins*dt, stop-start):
        raise ValueError('Bin width must divide the response window')
    padding = int(np.ceil(4*sigma/dt))
    edges = start + np.arange(-padding, n_bins+padding+1)*dt
    times = start + (np.arange(n_bins)+.5)*dt
    fig, axes = plt.subplots(len(units), 2, figsize=(14, 3.2*len(units)+1.7), sharex=True, squeeze=False)
    curves, support = [], []
    with Recording(source_cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        metadata = recording.units.set_index('id')
        bounds = recording.intervals('behavior')-origin
        for row, unit in enumerate(units.itertuples(index=False)):
            table = tables[unit.unit_id]
            covered = np.zeros(len(table), dtype=bool)
            for low, high in bounds:
                covered |= (table.onset_s+edges[0] >= low) & (table.onset_s+edges[-1] <= high)
            table['response_covered'] = covered
            spikes = recording.spikes(int(metadata.loc[unit.unit_id, 'source_unit_row']))-origin
            if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                raise ValueError('Expected sorted spike timestamps')
            event_edges = table.onset_s.to_numpy()[:, None]+edges
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            np.testing.assert_array_equal(counts.sum(axis=1),
                np.searchsorted(spikes, event_edges[:, -1], side='left')-
                np.searchsorted(spikes, event_edges[:, 0], side='left'))
            rates = counts/dt
            if sigma:
                rates = gaussian_filter1d(rates, sigma/dt, axis=1)
            rates = rates[:, padding:padding+n_bins]
            maximum = 0.
            for col, outcome in enumerate(OUTCOMES):
                ax = axes[row, col]
                for group, (name, color) in enumerate(zip(RANGE_NAMES, RANGE_COLORS)):
                    assigned = table.outcome.eq(outcome).to_numpy() & table.angle_group.eq(group).to_numpy()
                    selected = assigned & covered
                    n = int(selected.sum())
                    record = dict(unit_id=unit.unit_id, outcome=outcome, angle_range=name,
                                  assigned_trials=int(assigned.sum()), plotted_trials=n)
                    if not n:
                        support.append(record)
                        continue
                    mean = rates[selected].mean(axis=0)
                    sem = rates[selected].std(axis=0, ddof=1)/np.sqrt(n) if n > 1 else np.zeros(n_bins)
                    ax.plot(times, mean, lw=1.8, color=color, label=f'{name} (n={n})')
                    ax.fill_between(times, np.maximum(0, mean-sem), mean+sem, color=color, alpha=.18)
                    maximum = max(maximum, float((mean+sem).max()))
                    part = table.loc[selected]
                    cue = float((part.cue_s-part.onset_s).median())
                    offset = float((part.offset_s-part.onset_s).median())
                    height = .96-.06*group
                    ax.plot(cue, height, marker='v', color=color, ms=5, transform=ax.get_xaxis_transform())
                    ax.plot(offset, height, marker='s', color=color, ms=4, transform=ax.get_xaxis_transform())
                    record.update(median_angle_deg=float(part.angle_deg.median()),
                                  median_cue_relative_s=cue, median_offset_relative_s=offset)
                    support.append(record)
                    curves.append(pd.DataFrame(dict(unit_id=unit.unit_id, outcome=outcome, angle_range=name,
                        trials=n, time_from_onset_s=times, mean_rate_hz=mean, sem_rate_hz=sem)))
                ax.axvline(0, color='#555555', ls='--', lw=1)
                ax.set_title(f'Neuron {unit.unit_id} · {unit.region} · {unit.cell_type} — {outcome.upper()}',
                             fontsize=12, loc='left')
                ax.set(xlim=(start, stop), ylabel='Firing rate (Hz)')
                ax.spines[['top', 'right']].set_visible(False)
                ax.grid(axis='y', alpha=.15)
                ax.legend(loc='upper right', fontsize=9, frameon=False, ncol=3)
                ax.text(.98, .53, f'Angle cutoffs: {unit.lower_angle_cutoff_deg:.1f}°, '
                        f'{unit.upper_angle_cutoff_deg:.1f}°', transform=ax.transAxes,
                        fontsize=8, ha='right', color='#555555')
            for ax in axes[row]:
                ax.set_ylim(0, max(1., maximum*1.18))
    fig.suptitle('Actual response shapes along the preference-angle gradient', fontsize=22, y=.98)
    fig.text(.51, .949, f'Bout-onset aligned · {dt*1000:g}-ms bins · {sigma*1000:g}-ms Gaussian σ · Mean ± SEM',
             ha='center', fontsize=12)
    fig.text(.51, .924, 'Low / middle / high: thirds of each neuron’s angle distribution, '
             'with shared cutoffs across reward and omission', ha='center', fontsize=11)
    fig.supxlabel('Time from lick-bout onset (s)', y=.045, fontsize=15)
    fig.text(.51, .018, 'Display ranges, not clusters; equal angles stay together. '
             'Dashed line: onset · ▼: median cue · ■: median bout offset\n'
             'These are descriptive averages of the same trials used to measure the angle.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, top=.89, bottom=.085, hspace=.40, wspace=.20)
    path = output/'preference_angle_response_shapes.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.concat(curves, ignore_index=True).to_csv(output/'response_curves.csv', index=False)
    pd.DataFrame(support).to_csv(output/'response_support.csv', index=False)
    print(f'Saved {path}', flush=True)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    source_cfg = OmegaConf.load(source/'config.yaml')
    rows = pd.read_csv(source/'row_order.csv').sort_values('row_rank')
    n = int(cfg.bottom_neurons)
    if n != cfg.bottom_neurons or not 1 <= n <= len(rows) or not rows.unit_id.is_unique:
        raise ValueError('Invalid source neurons or requested neuron count')
    units = rows.tail(n).copy().reset_index(drop=True)
    trials = pd.read_csv(source/'trials.csv')
    if not trials.trial_index.is_unique or not trials.cue_s.is_monotonic_increasing:
        raise ValueError('Source trials must be unique and chronological')
    with np.load(source/'cache/bout_preference.npz') as cache:
        np.testing.assert_array_equal(cache['trial_indices'], trials.trial_index)
        indices = pd.Index(cache['unit_ids']).get_indexer(units.unit_id)
        if np.any(indices < 0):
            raise ValueError('Selected neurons missing from source cache')
        counts = np.stack([cache['cue_to_onset_counts'][:, indices],
                           cache['within_bout_counts'][:, indices]], axis=-1)
        durations = cache['interval_durations_s'].copy()
        pooled_rates = np.stack([cache['pooled_cue_to_onset_rate_hz'][:, indices],
                                 cache['pooled_within_bout_rate_hz'][:, indices]], axis=-1)
    valid_intervals = (trials.status.eq('included').to_numpy() & np.isfinite(durations).all(axis=1)
                       & (durations > 0).all(axis=1))
    rates = np.full_like(counts, np.nan)
    rates[valid_intervals] = counts[valid_intervals]/durations[valid_intervals, None, :]
    angles, pooled_angles = preference_angle(rates), preference_angle(pooled_rates)
    tables, summaries = {}, []
    for u, unit in enumerate(units.itertuples(index=False)):
        groups, cutoffs = angle_ranges(angles[:, u])
        units.loc[u, 'lower_angle_cutoff_deg'], units.loc[u, 'upper_angle_cutoff_deg'] = cutoffs
        table = trials[['trial_index', 'outcome', 'outcome_trial', 'cue_s', 'onset_s', 'offset_s']].copy()
        table['unit_id'] = unit.unit_id
        table['pre_bout_rate_hz'], table['during_bout_rate_hz'] = rates[:, u].T
        table['angle_deg'], table['pooled_angle_deg'], table['angle_group'] = angles[:, u], pooled_angles[:, u], groups
        table['status'] = np.where(~valid_intervals, 'invalid_interval',
                                   np.where(np.isfinite(angles[:, u]), 'defined', 'silent'))
        tables[unit.unit_id] = table
        for outcome in OUTCOMES:
            part = table.loc[table.outcome.eq(outcome)]
            summaries.append(dict(unit_id=unit.unit_id, outcome=outcome, trials=len(part),
                defined_trials=int(part.angle_deg.notna().sum()), silent_trials=int(part.status.eq('silent').sum()),
                invalid_trials=int(part.status.eq('invalid_interval').sum()),
                median_angle_deg=float(part.angle_deg.median())))
    output.mkdir(parents=True, exist_ok=True)
    units.to_csv(output/'selected_neurons.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    plot_trajectories(units, tables, int(source_cfg.rolling_trials), output)
    plot_responses(cfg, source_cfg, units, tables, output)
    pd.concat(tables.values(), ignore_index=True).to_csv(output/'trial_angles.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'angle_summary.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
