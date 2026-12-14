"""Same-session count correlations, task residuals, and fine-time overlap checks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.recording import Recording


def plot_session_scatter(output, global_unit_id):
    tests = pd.read_csv(output / 'neuron_tests.csv')
    reference = tests.loc[tests.global_unit_id.eq(global_unit_id) & tests.test.eq('pre_action')]
    if len(reference) != 1:
        raise ValueError('Expected one reference unit')
    reference = reference.iloc[0]
    destination = output / f'{reference.recording}_unit_{int(reference.unit_id)}_correlations'
    correlations_table = pd.read_csv(destination / 'unit_correlations.csv')
    rates = pd.read_csv(output / 'condition_rate_changes_all_units.csv')
    session_ids = tests.loc[tests.recording.eq(reference.recording), 'global_unit_id'].unique()
    rates = rates.loc[rates.test.eq('pre_action') & rates.global_unit_id.isin(session_ids)]
    target = rates.loc[rates.global_unit_id.eq(global_unit_id)].iloc[0]
    peers = rates.loc[~rates.global_unit_id.eq(global_unit_id)].merge(
        correlations_table[['global_unit_id', 'behavior_r_100ms']], on='global_unit_id',
        how='left', validate='one_to_one')
    if len(peers) != len(correlations_table) or peers.behavior_r_100ms.isna().any():
        raise ValueError('Scatter and correlation unit inventories differ')
    extent = rates[['x_change_hz', 'y_change_hz']].to_numpy()
    low, high = min(0., extent.min()), max(0., extent.max())
    padding = max(.5, (high - low) * .1)
    limits = low - padding, high + padding
    color_limit = max(.1, np.ceil(peers.behavior_r_100ms.abs().max() * 10) / 10)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8.5, 7.2), layout='constrained')
    ax.plot(limits, limits, ls='--', color='#aaaaaa', lw=1, zorder=0)
    ax.axhline(0, color='#bbbbbb', lw=.9, zorder=0)
    ax.axvline(0, color='#bbbbbb', lw=.9, zorder=0)
    points = ax.scatter(peers.x_change_hz, peers.y_change_hz, c=peers.behavior_r_100ms,
                        cmap='RdBu_r', vmin=-color_limit, vmax=color_limit, s=65,
                        edgecolor='#555555', linewidth=.45)
    ax.scatter(target.x_change_hz, target.y_change_hz, marker='*', s=230, color='black',
               edgecolor='white', linewidth=.6, label=f'Reference unit {int(reference.unit_id)}', zorder=4)
    ax.set(xlim=limits, ylim=limits, aspect='equal',
           xlabel='Left trials: Δ firing rate (Hz)', ylabel='Right trials: Δ firing rate (Hz)',
           title=f'{reference.session} · {len(rates)} units\n−0.55 to −0.05 s before choice')
    ax.legend(frameon=False, loc='upper left', fontsize=10)
    ax.grid(alpha=.12)
    fig.colorbar(points, ax=ax, shrink=.8,
                 label=f'Pearson r with unit {int(reference.unit_id)} · session counts, 100 ms bins')
    path = destination / 'action_scatter_by_correlation.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'Saved {len(peers)} peers and one reference unit: {path}')


def correlations(reference, matrix):
    x = reference - reference.mean()
    y = matrix - matrix.mean(axis=0)
    denominator = np.sqrt((x @ x) * np.sum(y * y, axis=0))
    return np.divide(x @ y, denominator, out=np.full(matrix.shape[1], np.nan), where=denominator > 0)


def coincidence_fraction(reference, candidate, tolerance=.0001):
    positions = np.searchsorted(candidate, reference)
    following = candidate[np.minimum(positions, len(candidate) - 1)]
    preceding = candidate[np.maximum(positions - 1, 0)]
    distance = np.minimum(np.abs(reference - preceding), np.abs(reference - following))
    return np.mean(distance <= tolerance)


def run(output, global_unit_id):
    cfg = OmegaConf.load(output / 'config.yaml')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    entry = tests.loc[tests.global_unit_id.eq(global_unit_id) & tests.test.eq('pre_action')]
    if len(entry) != 1:
        raise ValueError('Expected one encoding-tested reference unit')
    entry = entry.iloc[0]
    folder = output / 'cache' / entry.recording
    metadata = pd.read_csv(folder / 'units.csv')
    trials = pd.read_csv(folder / 'trials.csv')
    trials = trials.loc[trials.neural_eligible].reset_index(drop=True)
    with np.load(folder / 'responses.npz') as arrays:
        np.testing.assert_array_equal(metadata.id, arrays['unit_id'])
        np.testing.assert_array_equal(trials.stored_trial_index, arrays['stored_trial_index'])
        eligible = metadata.encoding_activity_eligible.to_numpy(bool)
        counts = np.concatenate([arrays['pre_counts'], arrays['post_counts']], axis=2)[:, eligible].astype(float)
    units = metadata.loc[eligible].reset_index(drop=True)
    if not units.drift_ptp.notna().all() or not units.decoder_label.isin(['sua', 'mua']).all():
        raise ValueError('Candidate units fail requested filters')
    reference_index = np.flatnonzero(units.global_unit_id.eq(global_unit_id))[0]
    result = units[['global_unit_id', 'id', 'ccf_acronym', 'label', 'decoder_label',
                    'device_name', 'peak_channel', 'drift_ptp', 'ccf_ap', 'ccf_ml', 'ccf_dv']].copy()
    population_counts = {}
    with Recording(str(cfg.recording_root) + '/' + entry.recording + '.h5') as recording:
        bounds = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
        spikes = []
        for unit in units.itertuples():
            values = recording.spikes(int(unit.source_unit_row))
            pieces = [values[(values >= low) & (values < high)] for low, high in bounds]
            spikes.append(np.concatenate(pieces))
        for width in [.02, .1]:
            matrices = []
            for low, high in bounds:
                edges = low + np.arange(int(np.floor((high - low) / width)) + 1) * width
                if len(edges) < 2:
                    continue
                matrices.append(np.column_stack([np.diff(np.searchsorted(values, edges, side='left'))
                                                  for values in spikes]))
            matrix = np.concatenate(matrices).astype(float)
            population_counts[width] = (matrix, matrices)
            result[f'behavior_r_{int(width * 1000)}ms'] = correlations(matrix[:, reference_index], matrix)
        result['reference_spikes_coincident_0p1ms_fraction'] = [
            coincidence_fraction(spikes[reference_index], values) for values in spikes]
        result['candidate_spikes_coincident_0p1ms_fraction'] = [
            coincidence_fraction(values, spikes[reference_index]) for values in spikes]
        result['session_rate_hz'] = [len(values) / np.diff(bounds, axis=1).sum() for values in spikes]

    # Remove each condition's average response separately in every time bin,
    # along with smooth changes across the session. Correlate remaining counts.
    condition = 2 * trials.animal_response.to_numpy(int) + trials.rewarded.to_numpy(int)
    time = trials.stored_trial_index.to_numpy(float)
    time = (time - time.mean()) / time.std()
    design = np.column_stack([np.eye(4)[condition], time, time**2, time**3])
    flat = counts.reshape(len(trials), -1)
    residuals = (flat - design @ np.linalg.lstsq(design, flat, rcond=None)[0]).reshape(counts.shape)
    matrix = residuals.transpose(0, 2, 1).reshape(-1, len(units))
    result['task_residual_r'] = correlations(matrix[:, reference_index], matrix)
    raw_trials = counts.transpose(0, 2, 1).reshape(-1, len(units))
    result['raw_trial_r'] = correlations(raw_trials[:, reference_index], raw_trials)
    total = residuals.sum(axis=2)
    result['trial_total_residual_r'] = correlations(total[:, reference_index], total)
    for name, subset in [('first_half', slice(None, len(trials) // 2)),
                         ('second_half', slice(len(trials) // 2, None))]:
        part = residuals[subset].transpose(0, 2, 1).reshape(-1, len(units))
        result[f'residual_r_{name}'] = correlations(part[:, reference_index], part)
    result['same_peak_channel'] = result.peak_channel.eq(units.iloc[reference_index].peak_channel) & \
        result.device_name.eq(units.iloc[reference_index].device_name)
    coordinates = units[['ccf_ap', 'ccf_ml', 'ccf_dv']].to_numpy(float)
    result['ccf_distance_um'] = np.linalg.norm(coordinates - coordinates[reference_index], axis=1)
    result = result.loc[~result.global_unit_id.eq(global_unit_id)].copy()
    result = result.sort_values('task_residual_r', ascending=False)
    destination = output / f'{entry.recording}_unit_{int(entry.unit_id)}_correlations'
    destination.mkdir(exist_ok=True)
    result.to_csv(destination / 'unit_correlations.csv', index=False)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    for ax, field, title in zip(axes, ['behavior_r_100ms', 'task_residual_r'],
                                ['Behavioral session · 100 ms bins', 'Trial windows · task-response residuals']):
        top = result.nlargest(10, field).iloc[::-1]
        labels = [f'{int(row.id)} · {row.ccf_acronym} · {row.label} · {row.decoder_label.upper()}'
                  for row in top.itertuples()]
        bars = ax.barh(np.arange(len(top)), top[field], color='#4081b4', height=.65)
        ax.bar_label(bars, labels=[f'{value:.3f}' for value in top[field]], padding=4, fontsize=9)
        ax.set(yticks=np.arange(len(top)), yticklabels=labels, xlabel='Pearson correlation with unit 251',
               title=title, xlim=(min(0, top[field].min() * 1.1), max(.2, top[field].max() * 1.2)))
        ax.grid(axis='x', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f'{entry.session} · strongest positive spike-count correlations', fontsize=14)
    fig.savefig(destination / 'correlation_rankings.png', dpi=180)
    plt.close(fig)

    # Fine temporal cross-correlation of continuous counts (within each interval).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    matrices = population_counts[.02][1]
    lag_rows = []
    for ax, candidate in zip(axes, result.head(3).itertuples()):
        index = np.flatnonzero(units.id.eq(candidate.id))[0]
        lag_values = []
        for lag in range(-25, 26):
            pairs = [(m[:, reference_index], m[:, index]) if lag == 0 else
                     (m[:-lag, reference_index], m[lag:, index]) if lag > 0 else
                     (m[-lag:, reference_index], m[:lag, index]) for m in matrices]
            x = np.concatenate([pair[0] for pair in pairs])
            y = np.concatenate([pair[1] for pair in pairs])
            value = correlations(x, y[:, None])[0]
            lag_values.append(value)
            lag_rows.append(dict(unit_id=candidate.id, lag_s=lag * .02, correlation=value))
        ax.plot(np.arange(-25, 26) * .02, lag_values, color='#4081b4')
        ax.axvline(0, color='#888888', ls='--', lw=.8)
        ax.set(title=f'Unit {int(candidate.id)} · {candidate.ccf_acronym} · {candidate.decoder_label.upper()}',
               xlabel='Candidate lag relative to unit 251 (s)', ylabel='Spike-count correlation (20 ms bins)')
    fig.savefig(destination / 'top_residual_unit_lag_correlations.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(lag_rows).to_csv(destination / 'top_residual_unit_lag_correlations.csv', index=False)
    columns = ['id', 'ccf_acronym', 'label', 'decoder_label', 'behavior_r_100ms', 'behavior_r_20ms',
               'task_residual_r', 'trial_total_residual_r', 'residual_r_first_half', 'residual_r_second_half',
               'reference_spikes_coincident_0p1ms_fraction', 'candidate_spikes_coincident_0p1ms_fraction',
               'same_peak_channel', 'ccf_distance_um']
    print(f'{len(result)} candidates; {len(trials)} trials; reference {global_unit_id}')
    print(result[columns].head(10).to_string(index=False))
    print('Most negative residual correlations:')
    print(result[['id', 'task_residual_r', 'behavior_r_100ms']].tail(3).to_string(index=False))
    print(destination)
