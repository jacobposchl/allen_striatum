"""Condition-specific bout-response heatmaps in chronological trial order."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
CONDITION_COLORS = ['#cc3d83', '#7d3c98', '#d47712', '#218c4a']



def bin_edges(start, stop, dt):
    """Anchor bins to bout onset, clipping boundary bins to the requested window."""
    interior = np.arange(np.floor(start / dt), np.ceil(stop / dt) + 1) * dt
    return np.r_[start, interior[(interior > start + 1e-9) & (interior < stop - 1e-9)], stop]


def color_norm(cfg, lower, upper):
    if cfg.get('color_scale', 'symlog') == 'linear':
        return Normalize(vmin=lower, vmax=upper)
    return SymLogNorm(linthresh=float(cfg.symlog_linear_threshold),
                      vmin=lower, vmax=upper, base=10)


def neural_color_label(cfg):
    label = ('Within-trial firing-rate z-score' if cfg.get('normalization') == 'trial_window'
             else 'Within-condition firing-response z-score')
    scale = 'linear' if cfg.get('color_scale', 'symlog') == 'linear' else 'signed log'
    return f'{label} · {scale} scale'

def draw_heatmaps(cfg, heatmaps, trial_counts, axes, norm=None, bout_ends=None):
    """Draw one unit's four conditions, optionally using a composite-wide color scale."""
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#ededed')
    if norm is None:
        cap = float(cfg.get('neural_color_limit', max(float(np.nanmax(abs(heatmaps))), .1)))
        norm = color_norm(cfg, -cap, cap)
    cap = norm.vmax
    ticks = (np.linspace(-cap, cap, 7) if cfg.get('color_scale') == 'linear'
             else np.array([-10, -3, -1, -.3, -.1, 0, .1, .3, 1, 3, 10]))
    time_ticks = np.unique(np.r_[float(cfg.response_start_s),
                                np.arange(np.ceil(cfg.response_start_s), cfg.response_stop_s, 1),
                                float(cfg.response_stop_s)])
    for index, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        n = int(trial_counts[index])
        edges = bin_edges(float(cfg.response_start_s), float(cfg.response_stop_s), float(cfg.bin_size_s))
        image = ax.pcolormesh(edges, np.arange(n + 1) + .5, heatmaps[index, :n],
                              shading='flat', cmap=cmap, norm=norm)
        ax.set_ylim(n + .5, .5)
        ax.axvline(0, color='#239447', lw=2.2)
        if bout_ends is not None:
            window_ends = bout_ends.loc[bout_ends.condition.eq(condition)]
            ranks = window_ends.condition_trial.to_numpy()
            np.testing.assert_array_equal(ranks, np.arange(1, n + 1))
            means = window_ends.mean_duration_s.to_numpy()
            if n > 1:
                # Shape-preserving interpolation passes through every window mean without overshoot.
                curve_trials = np.linspace(1, n, (n - 1) * 12 + 1)
                curve_ends = PchipInterpolator(ranks, means)(curve_trials)
                ax.plot(curve_ends, curve_trials, color='#7b3294', lw=2.2)
            else:
                ax.axvline(float(means[0]), color='#7b3294', lw=2.2)
        trial_ticks = np.unique(np.r_[1, np.arange(25, n, 25), n])
        if len(trial_ticks) > 2 and trial_ticks[-1] - trial_ticks[-2] < 10:
            trial_ticks = np.delete(trial_ticks, -2)
        ax.set(xticks=time_ticks, yticks=trial_ticks,
               title=condition.replace('_', ' · ').title())
        ax.title.set_fontsize(14)
        ax.title.set_color(CONDITION_COLORS[index] if cfg.get('colored_condition_titles', True) else '#222222')
    return image, ticks[abs(ticks) <= cap]


def plot(cfg, unit, heatmaps, trial_counts):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True)
    fig.subplots_adjust(left=.10, right=.85, top=.89, bottom=.10, wspace=.22, hspace=.19)
    _, bout_ends = bout_end_summary(cfg)
    image, ticks = draw_heatmaps(cfg, heatmaps, trial_counts, axes, bout_ends=bout_ends)
    fig.supxlabel('Time from bout onset (s)', x=.475, y=.04, fontsize=13)
    fig.supylabel('Trial within condition (first → last)', x=.025, y=.495, fontsize=13, rotation=270, ha='center')
    cax = fig.add_axes([.89, .25, .02, .46])
    colorbar = fig.colorbar(image, cax=cax, ticks=ticks,
                           extend='both', label=neural_color_label(cfg))
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}'))
    fig.suptitle(f'December 10 · Unit {int(unit.id)} · {unit.ccf_acronym} · {unit.label} · {unit.decoder_label.upper()}',
                 fontsize=19, y=.98)
    fig.text(.475, .94, 'Bout-aligned response shapes across trials', ha='center', fontsize=14)
    path = resolve(cfg.output) / f'unit_{cfg.unit_id}_bout_response_evolution.png'
    fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    return path


def bout_end_summary(cfg):
    """Average aligned bout durations within trials, then in centered trial windows."""
    trials = pd.read_csv(resolve(cfg.output) / 'trials.csv')
    events = pd.read_csv(resolve(cfg.source) / 'psth_bout_events.csv')
    source_config = OmegaConf.load(resolve(cfg.source) / 'config.yaml')
    gap = float(source_config.bout_gap_s)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    margin = np.ceil(4 * sigma / dt) * dt
    start = float(cfg.response_start_s) - margin
    if cfg.get('normalization') != 'trial_window':
        start = min(float(cfg.baseline_start_s), start)
    stop = float(cfg.response_stop_s) + margin
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
    covered = np.zeros(len(events), bool)
    for lower, upper in bounds:
        covered |= (events.onset_s + start >= lower) & (events.onset_s + stop <= upper)
    events = events.loc[covered].copy()
    starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
    ends = np.r_[starts[1:] - 1, len(contacts) - 1]
    onsets = contacts[starts]
    indices = np.clip(np.searchsorted(onsets, events.onset_s), 0, len(onsets) - 1)
    previous = np.maximum(indices - 1, 0)
    indices = np.where(abs(onsets[previous] - events.onset_s.to_numpy()) <
                       abs(onsets[indices] - events.onset_s.to_numpy()), previous, indices)
    np.testing.assert_allclose(onsets[indices], events.onset_s, atol=1e-8, rtol=0)
    events['offset_s'] = contacts[ends[indices]]
    events['duration_s'] = events.offset_s - onsets[indices]
    # End times must have observed silence afterward, rather than end at a coverage boundary.
    complete = np.zeros(len(events), bool)
    for lower, upper in bounds:
        complete |= (events.onset_s - gap >= lower) & (events.offset_s + gap <= upper)
    if not complete.all():
        raise ValueError('An aligned bout has an unobserved boundary; cannot estimate its full duration')
    observed = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
                                                condition=('condition', 'first'), bouts=('onset_s', 'size'))
    observed = observed.reset_index().sort_values('onset_s').reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, trials[observed.columns], check_dtype=False)
    per_trial = events.groupby('trial_index').duration_s.mean()
    windows = trials[['trial_index', 'condition', 'condition_trial']].copy()
    windows['trial_duration_s'] = windows.trial_index.map(per_trial)
    window_trials = int(cfg.get('bout_end_rolling_trials', cfg.rolling_trials))
    if window_trials < 1:
        raise ValueError('Bout-end averaging requires a positive trial count')
    # Even windows contain one extra preceding trial (20 = 10 before + current + 9 after).
    preceding = window_trials // 2
    following = window_trials - preceding - 1
    for condition in CONDITIONS:
        selected = windows.loc[windows.condition.eq(condition)]
        durations = selected.trial_duration_s.to_numpy()
        for rank, row in enumerate(selected.index):
            lower, upper = max(0, rank - preceding), min(len(selected), rank + following + 1)
            windows.loc[row, 'mean_duration_s'] = durations[lower:upper].mean()
            windows.loc[row, 'window_trials'] = upper - lower
            windows.loc[row, 'first_trial_rank'] = lower + 1
            windows.loc[row, 'last_trial_rank'] = upper
    for column in ['window_trials', 'first_trial_rank', 'last_trial_rank']:
        windows[column] = windows[column].astype(int)
    return events, windows


def plot_combined(cfg, unit_results, path):
    """Four unit groups with smooth curves through centered-window mean bout ends."""
    if len(unit_results) != 4:
        raise ValueError('The combined layout expects four units')
    trials = pd.read_csv(resolve(cfg.output) / 'trials.csv')
    events, bout_ends = bout_end_summary(cfg)
    for unit, _, trial_counts in unit_results:
        np.testing.assert_array_equal(trial_counts, [trials.condition.eq(c).sum() for c in CONDITIONS])
        saved_trials = pd.read_csv(path.parent / f'unit{int(unit.id)}_bout_response_evolution/trials.csv')
        pd.testing.assert_frame_equal(trials, saved_trials)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(20, 16))
    outer = fig.add_gridspec(2, 2, left=.07, right=.98, bottom=.13, top=.85,
                             wspace=.20, hspace=.40)
    cap = float(cfg.get('neural_color_limit',
                        max(max(float(np.nanmax(abs(values))) for _, values, _ in unit_results), .1)))
    neural_norm = color_norm(cfg, -cap, cap)
    for position, (unit, heatmaps, trial_counts) in enumerate(unit_results):
        row, column = divmod(position, 2)
        group = outer[row, column].subgridspec(2, 2, wspace=.18, hspace=.30)
        axes = np.array([[fig.add_subplot(group[r, c]) for c in range(2)] for r in range(2)])
        image, ticks = draw_heatmaps(cfg, heatmaps, trial_counts, axes,
                                     norm=neural_norm, bout_ends=bout_ends)
        for r in range(2):
            for ax in axes[r]:
                ax.tick_params(labelsize=10, labelbottom=(r == 1))
        left, right = axes[0, 0].get_position(), axes[0, 1].get_position()
        label = unit.label if unit.label in ['D1', 'D2'] else 'Unknown'
        title = f'Unit {int(unit.id)} · {unit.ccf_acronym} · {label} · {unit.decoder_label.upper()}'
        fig.text((left.x0 + right.x1) / 2, left.y1 + .045, title,
                 ha='center', va='bottom', fontsize=18)
    cax = fig.add_axes([.27, .045, .50, .013])
    colorbar = fig.colorbar(image, cax=cax, ticks=ticks, orientation='horizontal',
                           extend='both', label=neural_color_label(cfg))
    colorbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:g}'))
    fig.legend(handles=[Line2D([0], [0], color='#239447', lw=2.2, label='Bout onset'),
                        Line2D([0], [0], color='#7b3294', lw=2.2, label=f"Mean bout end ({int(cfg.get('bout_end_rolling_trials', cfg.rolling_trials))} trials)")],
               loc='upper center', bbox_to_anchor=(.5, .96), ncol=2, frameon=False, fontsize=13)
    fig.suptitle('December 10', fontsize=25, y=.995)
    fig.supxlabel('Time from bout onset (s)', x=.52, y=.085, fontsize=15)
    fig.supylabel('Trial within condition (first → last)', x=.025, y=.50,
                  fontsize=15, rotation=270, ha='center')
    fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)
    events.to_csv(path.parent / 'aligned_bout_durations.csv', index=False)
    bout_ends.to_csv(path.parent / 'rolling_bout_end_by_trial.csv', index=False)
    (path.parent / 'mean_bout_end_by_condition.csv').unlink(missing_ok=True)
    print(f"Bout-end curves: {len(bout_ends)} centered {int(cfg.get('bout_end_rolling_trials', cfg.rolling_trials))}-trial means; "
          'shape-preserving interpolation between trial rows', flush=True)
    return path


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    found = units.loc[units.id.eq(int(cfg.unit_id))]
    if len(found) != 1:
        raise ValueError('Expected exactly one matching unit in the source cohort')
    unit = found.iloc[0]
    events = pd.read_csv(source / 'psth_bout_events.csv')
    if events.empty or events.event_index.duplicated().any():
        raise ValueError('Expected unique, nonempty bout events')
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    if min(dt, int(cfg.rolling_trials), int(cfg.minimum_trials), float(cfg.symlog_linear_threshold)) <= 0 or sigma < 0:
        raise ValueError('Invalid bin, smoothing, window, or support setting')
    if int(cfg.rolling_trials) % 2 != 1 or cfg.minimum_trials > cfg.rolling_trials:
        raise ValueError('Use an odd rolling trial count and a compatible support threshold')
    within_trial = cfg.get('normalization') == 'trial_window'
    if not cfg.response_start_s < cfg.response_stop_s:
        raise ValueError('Response window must have positive duration')
    if not within_trial and not cfg.baseline_start_s < cfg.baseline_stop_s <= cfg.response_start_s:
        raise ValueError('Baseline must precede the response window')
    margin = np.ceil(4 * sigma / dt) * dt
    start = float(cfg.response_start_s) - margin
    if cfg.get('normalization') != 'trial_window':
        start = min(float(cfg.baseline_start_s), start)
    stop = float(cfg.response_stop_s) + margin
    edges = bin_edges(start, stop, dt)
    bins = len(edges) - 1
    if sigma and not np.allclose(np.diff(edges), dt):
        raise ValueError('Temporal smoothing requires equal-width bins')
    offsets = (edges[:-1] + edges[1:]) / 2
    response_mask = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        assert int(recording.units.iloc[int(unit.source_unit_row)].id) == int(unit.id)
        bounds = recording.intervals('behavior') - origin
        covered = np.zeros(len(events), bool)
        for lower, upper in bounds:
            covered |= (events.onset_s + start >= lower) & (events.onset_s + stop <= upper)
        print(f'Excluded {int((~covered).sum())} bouts with incomplete window coverage', flush=True)
        events = events.loc[covered].copy()
        audited, _ = audit_trials(recording)
        for event in events.itertuples():
            trial = audited.loc[event.trial_index]
            expected = f'{"left" if trial.animal_response == 0 else "right"}_{"reward" if trial.rewarded else "omission"}'
            assert trial.usable and event.condition == expected
            assert trial.goCue_start_time <= event.onset_s < trial.stop_time
        spikes = recording.spikes(int(unit.source_unit_row)) - origin
        if np.any(np.diff(spikes) < 0):
            raise ValueError('Unsorted spike train')
        event_edges = events.onset_s.to_numpy()[:, None] + edges
        counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
        totals = (np.searchsorted(spikes, event_edges[:, -1], side='left')
                  - np.searchsorted(spikes, event_edges[:, 0], side='left'))
        np.testing.assert_array_equal(counts.sum(axis=1), totals)
    trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
                                             condition=('condition', 'first'), bouts=('onset_s', 'size')).reset_index()
    trials = trials.sort_values('onset_s').reset_index(drop=True)
    mapping = pd.Series(trials.index, index=trials.trial_index)
    event_trial = mapping.loc[events.trial_index].to_numpy()
    summed = np.zeros((len(trials), bins))
    np.add.at(summed, event_trial, counts)
    rates = summed / trials.bouts.to_numpy()[:, None] / np.diff(edges)
    smoothed = gaussian_filter1d(rates, sigma / dt, axis=-1) if sigma else rates
    responses = smoothed[:, response_mask]
    if within_trial:
        changes = responses
        location = responses.mean(axis=1)
        scale = responses.std(axis=1, ddof=0)
        trial_zscores = np.full_like(responses, np.nan)
        np.divide(responses - location[:, None], scale[:, None],
                  out=trial_zscores, where=scale[:, None] > 1e-12)
        normalizations = trials[['trial_index', 'condition']].assign(
            mean_rate_hz=location, sd_rate_hz=scale)
        print(f'{int((scale <= 1e-12).sum())} constant trials have undefined z-scores (gray)', flush=True)
    else:
        baseline_mask = (offsets >= cfg.baseline_start_s) & (offsets < cfg.baseline_stop_s)
        baselines = rates[:, baseline_mask].mean(axis=-1)
        changes = responses - baselines[:, None]
        trial_zscores = np.full_like(changes, np.nan)
        normalizations = []
    trial_counts = np.array([trials.condition.eq(c).sum() for c in CONDITIONS])
    if (trial_counts < cfg.minimum_trials).any():
        raise ValueError('Each condition needs sufficient trials')
    heatmaps = np.full((4, trial_counts.max(), response_mask.sum()), np.nan)
    support = []
    half = int(cfg.rolling_trials) // 2
    for c, condition in enumerate(CONDITIONS):
        positions = np.flatnonzero(trials.condition.eq(condition))
        if not within_trial:
            location, scale = changes[positions].mean(), changes[positions].std(ddof=0)
            normalizations.append(dict(condition=condition, mean_change_hz=location, sd_change_hz=scale))
            if scale > 1e-12:
                trial_zscores[positions] = (changes[positions] - location) / scale
        for rank in range(len(positions)):
            lower, upper = max(0, rank - half), min(len(positions), rank + half + 1)
            selected = positions[lower:upper]
            valid = selected[np.isfinite(trial_zscores[selected]).all(axis=1)]
            support.append(dict(condition=condition, trial_rank=rank + 1, trials=len(selected),
                                valid_trials=len(valid),
                                first_trial_rank=lower + 1, last_trial_rank=upper,
                                first_min=trials.onset_s.iloc[selected[0]] / 60,
                                last_min=trials.onset_s.iloc[selected[-1]] / 60))
            if len(valid) >= cfg.minimum_trials:
                heatmaps[c, rank] = trial_zscores[valid].mean(axis=0)
        print(f'{condition}: {len(positions)} trials', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    baseline_cache = {} if within_trial else dict(trial_baseline_hz=baselines, trial_change_hz=changes)
    np.savez_compressed(output / 'cache/responses.npz', heatmaps_z=heatmaps, conditions=np.array(CONDITIONS),
                        offsets_s=offsets[response_mask], response_edges_s=edges[np.r_[response_mask, False] | np.r_[False, response_mask]],
                        trial_response_hz=responses,
                        **baseline_cache, trial_zscores=trial_zscores,
                        trial_counts=trial_counts)
    trials['condition_trial'] = trials.groupby('condition').cumcount() + 1
    trials.to_csv(output / 'trials.csv', index=False)
    pd.DataFrame(normalizations).to_csv(output / 'normalization.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'window_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(plot(cfg, unit, heatmaps, trial_counts))
    return unit, heatmaps, trial_counts


def plot_unit_columns(cfg):
    """Plot selected units on shared trial rows, optionally normalizing before averaging."""
    from src.experiments.tuning.bout_event_correlations import average_bouts
    output = resolve(cfg.output)
    source_units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    ids = list(map(int, cfg.unit_ids))
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(source_units.id):
        raise ValueError('Expected distinct unit IDs from the existing population')
    units = source_units.set_index('id').loc[ids].reset_index()
    events = pd.read_csv(resolve(cfg.bout_events))
    start, stop, dt = float(cfg.response_start_s), float(cfg.response_stop_s), float(cfg.bin_size_s)
    if dt <= 0 or start >= stop or not np.isclose((stop-start)/dt, round((stop-start)/dt)):
        raise ValueError('Require positive equal-width bins that divide the response window')
    window = int(cfg.get('rolling_trials', 1))
    minimum = int(cfg.get('minimum_trials', 1))
    normalized = cfg.get('normalization', 'none') == 'trial_window'
    if cfg.get('normalization', 'none') not in ['none', 'trial_window']:
        raise ValueError('Unsupported normalization')
    if window < 1 or window % 2 != 1 or not 1 <= minimum <= window:
        raise ValueError('Require an odd rolling window and valid minimum trial count')
    edges = np.linspace(start, stop, round((stop-start)/dt)+1)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events), bool)
        for lower, upper in recording.intervals('behavior') - origin:
            covered |= (events.onset_s + start >= lower) & (events.onset_s + stop <= upper)
        excluded = events.loc[~covered].copy()
        events = events.loc[covered].reset_index(drop=True)
        if events.empty:
            raise ValueError('No bouts have complete coverage of the requested window')
        trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
            condition=('condition', 'first'), bouts=('onset_s', 'size')).reset_index()
        trials = trials.sort_values('onset_s').reset_index(drop=True)
        trials.insert(0, 'displayed_trial', np.arange(1, len(trials)+1))
        audited, _ = audit_trials(recording)
        for trial in trials.itertuples():
            actual = audited.loc[trial.trial_index]
            expected = f'{"left" if actual.animal_response == 0 else "right"}_{"reward" if actual.rewarded else "omission"}'
            if not actual.usable or expected != trial.condition:
                raise ValueError('Saved bout trial assignment no longer matches trial metadata')
        event_trials = pd.Series(trials.index, index=trials.trial_index).loc[events.trial_index].to_numpy()
        aligned_edges = events.onset_s.to_numpy()[:, None] + edges
        rates = []
        for unit in units.itertuples():
            if recording.units.iloc[int(unit.source_unit_row)].id != unit.id:
                raise ValueError('Unit source row does not match the requested ID')
            spikes = recording.spikes(int(unit.source_unit_row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Spike timestamps must be sorted')
            counts = np.diff(np.searchsorted(spikes, aligned_edges, side='left'), axis=1)
            # Check the full-window total independently of the bin indexing.
            totals = np.array([np.count_nonzero((spikes >= row[0]) & (spikes < row[-1]))
                               for row in aligned_edges])
            np.testing.assert_array_equal(counts.sum(axis=1), totals)
            rates.append(average_bouts(counts / dt, event_trials, trials.bouts.to_numpy()))
    rates = np.stack(rates)
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError('Expected finite nonnegative firing rates')
    trial_values = rates.copy()
    if normalized:
        mean = rates.mean(axis=-1, keepdims=True)
        sd = rates.std(axis=-1, keepdims=True, ddof=0)
        trial_values = np.divide(rates-mean, sd, out=np.full_like(rates, np.nan), where=sd>1e-12)
    displayed = np.stack([pd.DataFrame(values).rolling(window, center=True, min_periods=minimum).mean().to_numpy()
                          for values in trial_values])
    support = np.stack([pd.Series(np.isfinite(values).all(axis=1).astype(int)).rolling(
        window, center=True, min_periods=1).sum().to_numpy() for values in trial_values])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/trial_firing_rates.npz', rates_hz=rates,
                        trial_values=trial_values, displayed_values=displayed, valid_trials=support, edges_s=edges,
                        unit_ids=np.array(ids), trial_indices=trials.trial_index.to_numpy())
    trials.to_csv(output / 'displayed_trials.csv', index=False)
    if len(excluded):
        excluded.to_csv(output / 'excluded_bouts.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, len(units), figsize=(5*len(units), 9), sharex=True, sharey=True, squeeze=False)
    cap = float(cfg.get('neural_color_limit', 3.)) if normalized else max(float(np.nanmax(displayed)), 1.)
    if cap <= 0:
        raise ValueError('Color limit must be positive')
    cmap = plt.get_cmap('RdBu_r' if normalized else 'magma_r').copy()
    cmap.set_bad('#cccccc')
    for index, (ax, unit) in enumerate(zip(axes[0], units.itertuples())):
        image = ax.imshow(displayed[index], origin='upper', aspect='auto', interpolation='nearest',
            extent=[start, stop, len(trials)+.5, .5], cmap=cmap, vmin=-cap if normalized else 0, vmax=cap)
        ax.axvline(0, color='#269d7b', lw=1.2)
        label = 'Unknown' if unit.label == 'Unlabeled' else unit.label
        ax.set(title=f'Unit {unit.id} · {unit.ccf_acronym} · {label} · {unit.decoder_label.upper()}',
               xticks=[-.5, 0, 1, 2, 3], yticks=np.unique(np.r_[1, np.arange(100,len(trials),100),len(trials)]))
    fig.suptitle('December 10', fontsize=21, y=.98)
    description = f'{len(trials)} trials · all choice/outcome types · {dt*1000:g} ms bins'
    if window > 1:
        description += f' · {window}-trial mean'
    fig.text(.47, .935, description, ha='center', fontsize=12)
    fig.supxlabel('Time from lick-bout onset (s)', x=.47, y=.035, fontsize=14)
    fig.supylabel('Trial (first → last)', x=.018, y=.49, fontsize=14)
    fig.subplots_adjust(left=.075, right=.87, bottom=.10, top=.86, wspace=.16)
    cax = fig.add_axes([.90,.24,.016,.48])
    color_label = 'Mean within-trial firing-rate z-score' if normalized else 'Firing rate (spikes/s)'
    fig.colorbar(image, cax=cax, label=color_label, extend='both' if normalized else 'neither')
    suffix = f'_zscore_average{window}' if normalized else ''
    filename = f'units_{"_".join(map(str,ids))}_bout_onset_{dt*1000:g}ms{suffix}.png'
    fig.savefig(output / filename, dpi=220, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    transform = (
        'For each neuron and trial separately, subtract the mean across all response-window bins and '
        'divide by the population standard deviation (ddof=0). Constant trials have undefined z-scores '
        'and are excluded from the local average. '
        if normalized else 'Use unnormalized firing rates. ')
    (output / 'methods.txt').write_text(
        f'Bout-onset-aligned responses; units {ids}. Window {start:g} to {stop:g} s; '
        f'{dt*1000:g} ms bins ({len(edges)-1} bins). Spike count divided by bin duration. '
        + transform + f'Then apply a centered {window}-trial arithmetic mean in pooled chronological order '
        f'({window//2} before, current, {window//2} after), requiring at least {minimum} defined trials. '
        'Truncate windows at recording edges. No additional temporal smoothing or log transform. '
        f'Shared linear color scale: {"-" if normalized else "0 to "}{cap:g} '
        f'{"to +"+str(cap)+" z; values outside saturate" if normalized else "spikes/s"}.\n'
        'Pool choice/outcome types, earliest at top; rolling windows may cross condition changes. '
        'When a trial contains multiple retained bouts, average their aligned firing rates before '
        'normalization, retaining one row per trial as in the population analysis.\n'
        f'{len(events)} retained bouts in {len(trials)} trials; {len(excluded)} bouts excluded for coverage; '
        f'{sum(trials.bouts>1)} trials average multiple bouts. Gray: insufficient defined trials.\n')
    print(f'{len(events)} bouts; {len(trials)} trials; {len(excluded)} excluded bouts', flush=True)
    if normalized:
        finite = displayed[np.isfinite(displayed)]
        print(f'Constant trials per unit: {np.sum(sd[...,0]<=1e-12,axis=1).tolist()}; '
              f'undefined displayed rows: {np.sum(~np.isfinite(displayed).all(axis=-1),axis=1).tolist()}; '
              f'{np.mean(abs(finite)>cap):.2%} of defined cells exceed the color limits', flush=True)
    print(output / filename, flush=True)
