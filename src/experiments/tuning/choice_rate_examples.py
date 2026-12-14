"""Choice-aligned response curves and chronological trial heatmaps for OLS examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.experiments.tuning.cell_type_firing_distributions import window_coverage
from src.experiments.tuning.choice_rate_plots import TERMS, load_validated_results
from src.experiments.tuning.choice_rate_timecourses import sliding_rates, trial_behavior


CONDITIONS = ['Left · reward', 'Left · omission', 'Right · reward', 'Right · omission']
CONDITION_COLORS = ['#168c87', '#168c87', '#8756a5', '#8756a5']


def aligned_trial_rates(spikes, events, edges, exposure):
    boundaries = events[:, None] + edges
    counts = np.diff(np.searchsorted(spikes, boundaries, side='left'), axis=1)
    bins = np.stack([boundaries[:, :-1], boundaries[:, 1:]], axis=-1)
    covered = window_coverage(bins.reshape(-1, 2), exposure).reshape(counts.shape)
    # A common width keeps every one-spike bin at exactly 20 Hz for 50 ms bins.
    bin_seconds = (edges[-1] - edges[0]) / (len(edges) - 1)
    rates = counts / bin_seconds
    rates[~covered] = np.nan
    return rates


def condition_curves(rates, panels, blocks, bootstrap_samples, seed):
    """Trial means and pointwise percentile bands, resampling whole trial blocks."""
    block_ids, inverse = np.unique(blocks, return_inverse=True)
    n_blocks = len(block_ids)
    weights = np.random.default_rng(seed).multinomial(
        n_blocks, np.full(n_blocks, 1 / n_blocks), size=bootstrap_samples)
    curves = []
    for panel in range(4):
        selected = panels == panel
        local = rates[selected]
        sums = np.zeros((n_blocks, rates.shape[1]))
        counts = np.zeros_like(sums)
        np.add.at(sums, inverse[selected], np.nan_to_num(local, nan=0.))
        np.add.at(counts, inverse[selected], np.isfinite(local))
        total_counts = counts.sum(axis=0)
        mean = np.divide(sums.sum(axis=0), total_counts,
                         out=np.full(rates.shape[1], np.nan), where=total_counts > 0)
        sampled_counts = weights @ counts
        sampled = np.divide(weights @ sums, sampled_counts,
                            out=np.full(sampled_counts.shape, np.nan), where=sampled_counts > 0)
        supported = total_counts > 0
        bounds = np.full((2, rates.shape[1]), np.nan)
        bounds[:, supported] = np.nanpercentile(sampled[:, supported], [2.5, 97.5], axis=0)
        curves.append((mean, bounds[0], bounds[1]))
    return curves


def select_examples(fitted, folds, audit, cfg):
    """Validate the explicit selections against documented illustration criteria."""
    examples = pd.DataFrame(OmegaConf.to_container(cfg.examples, resolve=True))
    if examples.global_unit_id.duplicated().any() or examples.code.duplicated().any():
        raise ValueError('Example neuron IDs and codes must be unique')
    examples = examples.merge(fitted, on='global_unit_id', validate='one_to_one', how='left')
    if examples.recording.isna().any():
        raise ValueError('Every selected neuron must occur in the fitted cohort')
    included = audit.loc[audit.status.eq('included')]
    condition_counts = included.groupby(['recording', 'choice_side', 'rewarded']).size().unstack(
        ['choice_side', 'rewarded']).reindex(columns=pd.MultiIndex.from_product([[0, 1], [0, 1]]),
                                          fill_value=0).fillna(0)
    examples['min_condition_trials'] = examples.recording.map(condition_counts.min(axis=1))
    for split in ['train', 'test']:
        columns = [f'{split}_condition_{condition}_trials' for condition in range(4)]
        minimum = folds.groupby('global_unit_id')[columns].min().min(axis=1)
        examples[f'min_{split}_condition_trials'] = examples.global_unit_id.map(minimum)
    improvements = folds.assign(improved=folds.model_sse < folds.baseline_sse)
    examples['folds_improved'] = examples.global_unit_id.map(
        improvements.groupby('global_unit_id').improved.sum())
    for statistic in ['beta', 't', 'se', 'fold_min', 'fold_max', 'fold_sign_consistent']:
        examples[statistic] = [row[f'{row.term}_{statistic}'] for _, row in examples.iterrows()]
    examples['time_adjusted_beta'] = [row[f'time_adjusted_{row.term}_beta']
                                      for _, row in examples.iterrows()]
    examples['relative_time_change'] = (examples.time_adjusted_beta - examples.beta).abs() / examples.beta.abs()
    examples['held_out_error_reduction_percent'] = 100 * examples.cv_relative_mse_gain
    policy = cfg.selection
    support = (examples.min_condition_trials.ge(policy.min_condition_trials)
               & examples.min_train_condition_trials.ge(policy.min_fold_condition_trials)
               & examples.min_test_condition_trials.ge(policy.min_fold_condition_trials))
    common = examples.cv_complete & examples.plotted & support & examples.t.abs().ge(policy.min_abs_t)
    same_fold_sign = (examples.fold_min * examples.beta > 0) & (examples.fold_max * examples.beta > 0)
    stable = (same_fold_sign & examples.folds_improved.eq(3)
              & examples.time_adjusted_beta.mul(examples.beta).gt(0)
              & examples.relative_time_change.le(policy.max_relative_time_change))
    for row in examples.itertuples():
        if not common.loc[row.Index] or row.beta * row.direction <= 0:
            raise ValueError(f'{row.code} fails support, uncertainty, or effect-direction criteria')
        if row.category == 'core':
            passes = stable.loc[row.Index] and abs(row.beta) >= policy.core_min_abs_beta_hz
        elif row.category == 'modest':
            passes = stable.loc[row.Index] and policy.modest_abs_beta_hz[0] <= abs(row.beta) <= policy.modest_abs_beta_hz[1]
        elif row.category == 'time_sensitive':
            passes = (abs(row.beta) >= policy.core_min_abs_beta_hz
                      and row.relative_time_change >= policy.time_sensitive_min_relative_change)
        else:
            raise ValueError(f'Unknown example category: {row.category}')
        if not passes:
            raise ValueError(f'{row.code} fails its stated selection criteria')
    core = examples.loc[examples.category.eq('core')]
    if set(zip(core.term, core.direction)) != {(term, sign) for term, _ in TERMS for sign in [-1, 1]} or len(core) != 6:
        raise ValueError('Expected one positive and one negative core example per term')
    if core.groupby('recording').size().max() > policy.max_core_per_recording:
        raise ValueError('Too many core illustrations from one recording')
    return examples


def recording_rate_trace(spikes, requested, exposure, bin_seconds, smoothing_seconds):
    """Smooth fine-bin counts over observed seconds throughout the behavioral recording."""
    start, stop = requested[0, 0], requested[-1, 1]
    edges = np.r_[np.arange(0, stop - start, bin_seconds), stop - start] + start
    centers = (edges[:-1] + edges[1:]) / 2
    observed = np.diff(sum(np.clip(edges - low, 0, high - low) for low, high in exposure))
    if not np.any(observed > 0):
        raise ValueError('No observed spike exposure for the recording trace')
    np.testing.assert_allclose(observed.sum(), np.diff(exposure, axis=1).sum())
    counts = np.zeros(len(centers), dtype=np.int64)
    expected_count = 0
    for low, high in exposure:
        first, last = np.searchsorted(spikes, [low, high], side='left')
        counts += np.histogram(spikes[first:last], bins=edges)[0]
        expected_count += last - first
    assert counts.sum() == expected_count
    rates = sliding_rates(counts, edges, observed, centers, smoothing_seconds)
    for column in np.unique([0, len(centers) // 2, len(centers) - 1]):
        if np.isnan(rates[column]):
            continue
        low = max(start, centers[column] - smoothing_seconds / 2)
        high = min(stop, centers[column] + smoothing_seconds / 2)
        overlap = np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
        weights = overlap / np.diff(edges)
        np.testing.assert_allclose(rates[column], counts @ weights / (observed @ weights), atol=1e-7)
    return dict(minutes=(centers - start) / 60, rates=rates, stop_minutes=(stop - start) / 60)


def trailing_lick_fraction(left, right, times, window_seconds):
    """Right fraction of observed lick counts in (time - window, time]."""
    counts = [np.searchsorted(events, times, side='right')
              - np.searchsorted(events, times - window_seconds, side='right')
              for events in [left, right]]
    total = counts[0] + counts[1]
    return np.divide(counts[1], total, out=np.full(len(times), np.nan), where=total > 0)


def behavior_ratio_traces(recording, requested, cfg, bin_seconds):
    """Trailing count balances on a bounded axis, including zero-denominator windows."""
    start = requested[0, 0]
    side_events = [recording.events(f'{side}_lick') for side in ['left', 'right']]
    raw_trials = read_trials(recording, 0)
    lick_times, right_fractions, outcome_times, reward_fractions = [], [], [], []
    for low, high in requested:
        parts = [events[(events >= low) & (events < high)] for events in side_events]
        edges = np.r_[np.arange(0, high - low, bin_seconds), high - low] + low
        times = (edges[:-1] + edges[1:]) / 2
        fraction = trailing_lick_fraction(*parts, times, cfg.lick_window_seconds)
        fraction[times - low < cfg.lick_window_seconds] = np.nan
        # Reset at observation gaps; before a complete window the ratio is unknown.
        lick_times.extend(np.r_[low, times, high, high])
        right_fractions.extend(np.r_[np.nan, fraction, fraction[-1] if len(fraction) else np.nan, np.nan])
        trials = trial_behavior(raw_trials, low, high, int(cfg.reward_window_trials))
        eligible = trials.loc[trials.reward_ratio_eligible]
        outcome_times.extend(np.r_[low, eligible.stop_time, high, high])
        reward_fractions.extend(np.r_[np.nan, eligible.window_reward_fraction,
                                     eligible.window_reward_fraction.iloc[-1], np.nan])
    return dict(lick_minutes=(np.asarray(lick_times) - start) / 60,
                right_fraction=np.asarray(right_fractions),
                outcome_minutes=(np.asarray(outcome_times) - start) / 60,
                reward_fraction=np.asarray(reward_fractions))


def draw_example(example, trials, rates, edges, curves, trace, behavior, cfg, path):
    centers = (edges[:-1] + edges[1:]) / 2
    fit_start, fit_stop = cfg.regression_window_s
    minimum = 1 / cfg.bin_seconds
    maximum = max(2 * minimum, float(np.nanmax(rates)))
    norm = LogNorm(vmin=minimum, vmax=maximum)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_under('white')
    cmap.set_bad('#d0d0d0')
    label = 'Untagged' if example.label == 'Unlabeled' else example.label
    term_label = dict(TERMS)[example.term]
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=(14.5, 10.3), layout='constrained')
        grid = fig.add_gridspec(5, 3, width_ratios=[1.35, 1, 1], height_ratios=[1, 1, .6, .45, .45])
        response = fig.add_subplot(grid[:2, 0])
        heatmaps = [fig.add_subplot(grid[row, col]) for row in range(2) for col in [1, 2]]
        recording_ax = fig.add_subplot(grid[2, :])
        lick_ax = fig.add_subplot(grid[3, :], sharex=recording_ax)
        outcome_ax = fig.add_subplot(grid[4, :], sharex=recording_ax)
        fig.suptitle(f'{example.code} · {example.display_name} · {example.region} · {label}\n'
                     f'{example.animal} · {example.session[:10]} · unit {example.unit_id}'
                     f' · held-out error reduction {example.held_out_error_reduction_percent:+.1f}%', fontsize=13)
        response.axvspan(fit_start, fit_stop, color='#c4c9cf', alpha=.25, zorder=0)
        for panel, (mean, low, high) in enumerate(curves):
            n = int(trials.panel.eq(panel).sum())
            response.fill_between(centers, low, high, color=CONDITION_COLORS[panel], alpha=.13, linewidth=0)
            response.plot(centers, mean, color=CONDITION_COLORS[panel],
                          linestyle='-' if panel % 2 == 0 else '--', linewidth=1.6,
                          label=f'{CONDITIONS[panel]} (n={n})')
        response.axvline(0, color='#555555', linestyle=':', linewidth=.8)
        curve_maximum = max(float(np.nanmax(high)) for _, _, high in curves)
        response.set(xlim=(edges[0], edges[-1]), ylim=(0, max(1., 1.25 * curve_maximum)),
                     xlabel='Time from choice lick (s)', ylabel='Mean firing rate (Hz)',
                     title=f'{term_label}: {example.beta:+.2f} Hz · t = {example.t:+.2f}')
        handles, labels = response.get_legend_handles_labels()
        handles.append(Patch(facecolor='#c4c9cf', alpha=.5, label='Regression window'))
        labels.append('Regression window')
        response.legend(handles, labels, frameon=False, fontsize=8, loc='upper center', ncol=2)
        response.grid(axis='y', alpha=.13)
        response.set_axisbelow(True)
        for panel, ax in enumerate(heatmaps):
            selected = trials.panel.eq(panel).to_numpy()
            part = rates[selected]
            original = trials.loc[selected, 'stored_trial_index'].to_numpy(int) + 1
            displayed = np.where(part == 0, minimum / 2, part)
            im = ax.imshow(displayed, extent=(edges[0], edges[-1], len(part) + .5, .5),
                           aspect='auto', interpolation='nearest', cmap=cmap, norm=norm)
            ticks = np.unique(np.linspace(0, len(part) - 1, min(4, len(part))).astype(int))
            ax.set(yticks=ticks + 1, yticklabels=original[ticks],
                   xticks=[-2, -1, 0, 1, 2, 3], xlim=(edges[0], edges[-1]),
                   title=f'{CONDITIONS[panel]} (n={len(part)})')
            ax.title.set_color(CONDITION_COLORS[panel])
            ax.axvline(0, color='#d25348', linestyle='--', linewidth=.8)
            for boundary in [fit_start, fit_stop]:
                ax.axvline(boundary, color='#555555', linestyle=':', linewidth=.7)
            if panel >= 2:
                ax.set_xlabel('Time from choice lick (s)')
            if panel % 2 == 0:
                ax.set_ylabel('Trial # (chronological)')
            ax.tick_params(labelsize=8)
        ticks = [minimum * 2**power for power in range(12) if minimum * 2**power <= maximum]
        if maximum > ticks[-1] * 1.2:
            ticks.append(maximum)
        bar = fig.colorbar(im, ax=heatmaps, fraction=.025, pad=.015, ticks=ticks,
                           format=FuncFormatter(lambda value, _: f'{value:g}'))
        bar.set_label('Firing rate (Hz; log)')
        bar.ax.yaxis.set_minor_locator(NullLocator())
        handles = [Patch(facecolor='white', edgecolor='.65', label='0 Hz')]
        if np.isnan(rates).any():
            handles.append(Patch(facecolor='#d0d0d0', edgecolor='none', label='Unobserved'))
        bar.ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.02),
                      frameon=False, fontsize=8)
        floor = float(cfg.recording_trace.log_rate_floor_hz)
        displayed_rates = np.maximum(trace['rates'], floor)
        recording_ax.plot(trace['minutes'], displayed_rates, color='#394d5e', linewidth=1.2)
        recording_ax.set(yscale='log', xlim=(0, trace['stop_minutes']),
                         ylim=(np.nanmin(displayed_rates) / 1.3, np.nanmax(displayed_rates) * 1.3),
                         ylabel='Firing rate (Hz; log)')
        span_decades = np.log10(recording_ax.get_ylim()[1] / recording_ax.get_ylim()[0])
        recording_ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1] if span_decades > 2 else [1, 2, 5]))
        clipped = np.any(trace['rates'] <= floor)
        recording_ax.yaxis.set_major_formatter(FuncFormatter(
            lambda value, _: f'≤{value:g}' if clipped and np.isclose(value, floor) else f'{value:g}'))
        recording_ax.yaxis.set_minor_locator(NullLocator())
        recording_ax.grid(axis='y', alpha=.13)
        recording_ax.set_axisbelow(True)
        lick_ax.step(behavior['lick_minutes'], behavior['right_fraction'], where='post',
                     color='#8756a5', linewidth=.8)
        lick_window = float(cfg.behavior_traces.lick_window_seconds)
        lick_ax.set(ylabel=f'Right : left licks\n(last {lick_window:g} s)',
                    yticks=[0, .5, 1], yticklabels=['0:1', '1:1', '1:0'])
        reward_window = int(cfg.behavior_traces.reward_window_trials)
        outcome_ax.step(behavior['outcome_minutes'], behavior['reward_fraction'], where='post',
                        color='#168c87', linewidth=.9)
        outcome_ax.set(ylabel=f'Reward : omission\n(last {reward_window} choice trials)',
                       yticks=np.arange(reward_window + 1) / reward_window,
                       yticklabels=[f'{n}:{reward_window - n}' for n in range(reward_window + 1)],
                       xlabel='Elapsed behavior-session time (min)')
        for ax in [lick_ax, outcome_ax]:
            ax.set_ylim(-.08, 1.08)
            ax.axhline(.5, color='#999999', linestyle=':', linewidth=.7, zorder=0)
            ax.grid(axis='y', alpha=.13)
            ax.set_axisbelow(True)
        for ax in [recording_ax, lick_ax]:
            ax.tick_params(labelbottom=False)
        for ax in [recording_ax, lick_ax, outcome_ax]:
            ax.yaxis.label.set_size(9)
            ax.tick_params(labelsize=9)
        fig.savefig(path, dpi=int(cfg.dpi))
        plt.close(fig)


def run(cfg):
    source, output = resolve(cfg.source_results), resolve(cfg.output)
    fitted, source_cfg, cfg.unit_filters = load_validated_results(source, cfg.get('unit_filters'))
    if source_cfg.window != 'choice_lick' or source_cfg.uncertainty.block_trials != 10:
        raise ValueError('These examples require the choice-lick model with 10-trial blocks')
    if cfg.alignment != 'choice_lick' or cfg.bin_seconds <= 0 or cfg.curve_bootstrap_samples < 100 or cfg.dpi <= 0:
        raise ValueError('Invalid alignment, bin width, bootstrap count, or figure resolution')
    trace_cfg = cfg.recording_trace
    trace_parameters = [trace_cfg.bin_seconds, trace_cfg.smoothing_seconds, trace_cfg.log_rate_floor_hz]
    if trace_cfg.domain != 'behavior' or not np.isfinite(trace_parameters).all() or min(trace_parameters) <= 0:
        raise ValueError('Recording traces require the behavior domain and positive bin, smoothing, and floor values')
    lick_window, reward_window = cfg.behavior_traces.lick_window_seconds, cfg.behavior_traces.reward_window_trials
    if not np.isfinite(lick_window) or lick_window <= 0:
        raise ValueError('The lick window must have a positive duration in seconds')
    if not np.isfinite(reward_window) or reward_window < 1 or int(reward_window) != reward_window:
        raise ValueError('The outcome window must contain a positive integer number of trials')
    window = np.asarray(cfg.window_s, dtype=float)
    if window.shape != (2,) or not np.isfinite(window).all() or window[1] <= window[0]:
        raise ValueError('Expected a finite, increasing plotting window')
    edges = np.linspace(window[0], window[1], round((window[1] - window[0]) / cfg.bin_seconds) + 1)
    if not np.allclose(np.diff(edges), cfg.bin_seconds):
        raise ValueError('The plotting window must contain a whole number of bins')
    audit = pd.read_csv(source / 'trial_audit.csv')
    folds = pd.read_csv(source / 'crossvalidation_folds.csv')
    examples = select_examples(fitted, folds, audit, cfg)
    predictions = pd.read_csv(source / 'held_out_predictions.csv')
    predictions = predictions.loc[predictions.global_unit_id.isin(examples.global_unit_id)]
    cfg.recording_root = source_cfg.recording_root
    cfg.regression_window_s = source_cfg.window_s
    cfg.regression_window = source_cfg.window
    cfg.bootstrap_block_trials = source_cfg.uncertainty.block_trials
    fit_window = np.asarray(cfg.regression_window_s)
    if not all(np.isclose(edges, value).any() for value in fit_window):
        raise ValueError('Regression boundaries must coincide with displayed bin edges')
    centers = (edges[:-1] + edges[1:]) / 2
    fit_bins = (centers >= fit_window[0]) & (centers < fit_window[1])
    output.mkdir(parents=True, exist_ok=True)
    trial_rows = []
    for recording_id, part in examples.groupby('recording', sort=False):
        with Recording(resolve(cfg.recording_root) / f'{recording_id}.h5') as recording:
            _, units = selected_units(recording, regions=list(source_cfg.regions), unit_filters=cfg.unit_filters)
            units = units.set_index('global_unit_id')
            trials = audit.loc[audit.recording.eq(recording_id) & audit.status.eq('included')]
            trials = trials.sort_values('stored_trial_index').copy()
            origin = float(recording.info['origin_s'])
            requested = recording.intervals('behavior')
            exposure = intersect(requested, recording._interval('spikes/domain'))
            behavior = behavior_ratio_traces(recording, requested, cfg.behavior_traces, trace_cfg.bin_seconds)
            for example in part.itertuples():
                spikes = recording.spikes(int(units.loc[example.global_unit_id].source_unit_row))
                rates = aligned_trial_rates(spikes, trials.choice_s.to_numpy(float) + origin, edges, exposure)
                ordered = trials.copy()
                ipsilateral = ordered.choice_side.eq(0 if example.hemisphere == 'Left' else 1)
                ordered['panel'] = 2 * ordered.choice_side.astype(int) + (1 - ordered.rewarded).astype(int)
                target = rates[:, fit_bins].mean(axis=1)
                saved = predictions.loc[predictions.global_unit_id.eq(example.global_unit_id)]
                saved = saved.set_index('stored_trial_index').reindex(ordered.stored_trial_index)
                np.testing.assert_allclose(target, saved.observed_rate_hz, rtol=1e-9, atol=1e-9)
                side, outcome = ipsilateral.to_numpy(float) - .5, ordered.rewarded.to_numpy(float) - .5
                design = np.column_stack([np.ones(len(ordered)), side, outcome, side * outcome])
                actual = np.linalg.lstsq(design, target, rcond=None)[0]
                expected = [example.intercept_beta, example.side_beta, example.outcome_beta, example.interaction_beta]
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
                curves = condition_curves(rates, ordered.panel.to_numpy(), ordered.block.to_numpy(),
                                          int(cfg.curve_bootstrap_samples), int(cfg.seed))
                trace = recording_rate_trace(spikes, requested, exposure,
                                             trace_cfg.bin_seconds, trace_cfg.smoothing_seconds)
                path = output / f'{example.code.lower()}_{example.term}.png'
                draw_example(example, ordered, rates, edges, curves, trace, behavior, cfg, path)
                for panel, condition in ordered.groupby('panel'):
                    trial_rows.append(dict(code=example.code, global_unit_id=example.global_unit_id,
                                           condition=CONDITIONS[panel], trials=len(condition),
                                           first_session_trial=int(condition.stored_trial_index.min()) + 1,
                                           last_session_trial=int(condition.stored_trial_index.max()) + 1,
                                           unobserved_bins=int(np.isnan(rates[ordered.panel.eq(panel)]).sum())))
                print(f'{example.code}: verified {len(ordered)} trial targets and all fitted coefficients; saved {path}', flush=True)
    columns = ['code', 'display_name', 'term', 'category', 'selection_reason', 'global_unit_id',
               'recording', 'animal', 'session', 'unit_id', 'region', 'label', 'beta', 't', 'se',
               'fold_min', 'fold_max', 'time_adjusted_beta', 'relative_time_change',
               'held_out_error_reduction_percent', 'folds_improved', 'min_condition_trials',
               'min_train_condition_trials', 'min_test_condition_trials']
    examples[columns].to_csv(output / 'selected_examples.csv', index=False)
    pd.DataFrame(trial_rows).to_csv(output / 'example_trial_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(examples[['code', 'display_name', 'beta', 't', 'held_out_error_reduction_percent']]
          .round(2).to_string(index=False))
