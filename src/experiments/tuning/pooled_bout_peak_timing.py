"""Population peak-timing heatmaps with all bout-containing trials in chronological order."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def pool_peak_times(rates, offsets, window_trials, minimum_trials):
    """Average firing curves across consecutive trials, then locate their peaks."""
    if not 1 <= minimum_trials <= window_trials:
        raise ValueError('Require 1 <= minimum_trials <= window_trials')
    before = window_trials // 2
    after = window_trials - before - 1
    count, units, events, _ = rates.shape
    latency = np.full((units, count, events), np.nan)
    boundary = np.zeros(latency.shape, bool)
    support = []
    for index in range(count):
        lower, upper = max(0, index - before), min(count, index + after + 1)
        support.append((lower, upper))
        if upper - lower >= minimum_trials:
            latency[:, index], boundary[:, index] = peak_timing(
                rates[lower:upper].mean(axis=0, dtype=np.float64), offsets)
    return latency, boundary, np.asarray(support)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    original = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(Path(original.source) / 'units.csv')
    trials = pd.read_csv(source / 'trials.csv')
    order_table = pd.read_csv(source / 'variance_row_order.csv')
    order = pd.Index(units.id).get_indexer(order_table.id)
    if (order < 0).any() or len(np.unique(order)) != len(units):
        raise ValueError('Existing row order does not match the population')
    with np.load(source / 'cache/peak_timing.npz') as cache:
        np.testing.assert_array_equal(units.id, cache['unit_ids'])
        rates, offsets, events = cache['trial_rate_hz'], cache['offsets_s'], cache['event_types']
    if rates.shape[:3] != (len(trials), len(units), len(events)) or not np.isfinite(rates).all():
        raise ValueError('Trial response cache is incomplete')
    if not trials.onset_s.is_monotonic_increasing or trials.trial_index.duplicated().any():
        raise ValueError('Trials must be unique and chronological')
    with Recording(original.recording) as recording:
        audited, _ = audit_trials(recording)
    matched = audited.loc[trials.trial_index]
    expected = np.char.add(np.where(matched.animal_response.eq(0), 'left', 'right'),
                          np.where(matched.rewarded, '_reward', '_omission'))
    np.testing.assert_array_equal(expected, trials.condition)
    if not matched.usable.all():
        raise ValueError('Unexpected unusable trial in the peak cache')
    trials['stored_trial_index'] = matched.stored_trial_index.to_numpy()
    trials['chosen_reward_probability'] = np.where(matched.animal_response.eq(0),
        matched.reward_probabilityL, matched.reward_probabilityR).astype(float)
    probabilities = trials.chosen_reward_probability.to_numpy()
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Invalid reward probabilities')
    latency, boundary, bounds = pool_peak_times(rates, offsets, int(cfg.rolling_trials), int(cfg.minimum_trials))
    trials['pooled_trial'] = np.arange(1, len(trials) + 1)
    trials['window_first_trial'] = bounds[:, 0] + 1
    trials['window_last_trial'] = bounds[:, 1]
    trials['window_trial_count'] = bounds[:, 1] - bounds[:, 0]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/peak_timing.npz', latency_s=latency, boundary_peak=boundary,
                        unit_ids=units.id.to_numpy(), trial_index=trials.trial_index.to_numpy(),
                        event_types=events, offsets_s=offsets, row_order=order)
    trials.to_csv(output / 'trials.csv', index=False)
    order_table.to_csv(output / 'row_order.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    for event_index, event in enumerate(events):
        plot(cfg, original, units.iloc[order], trials, latency[order, :, event_index], str(event), output)
    (output / 'methods.txt').write_text(
        f'Source trial firing curves: {source}/cache/peak_timing.npz, trial_rate_hz.\n'
        f'{len(units)} ACB/CP units and all {len(trials)} bout-containing trials retained by the original '
        'paired onset/offset coverage analysis. Other trials without an eligible bout are not fabricated '
        'or assigned a peak. X-axis is chronological rank among these included trials; original IDs '
        'and source condition labels are in trials.csv.\n'
        f'Recompute responses in centered {cfg.rolling_trials}-trial windows along the combined trial '
        'sequence, allowing choice and outcome to mix. Average the trial firing curves before finding '
        'the peak; do not average peak latencies or interleave the old within-condition smoothed values. '
        f'Edges truncate to at least {cfg.minimum_trials} trials. Multiple bouts were averaged within '
        'each trial in the source cache, so each trial receives equal weight.\n'
        f'Source temporal processing remains {original.bin_size_s:g}-s bins and Gaussian sigma '
        f'{original.smooth_sigma_s:g} s. Search interval: {original.response_start_s:g} to '
        f'{original.response_stop_s:g} s relative to each event. Contiguous tied maxima use their '
        'midpoint; flat or separated tied maxima are undefined (gray). Boundary maxima are retained. '
        'Linear color scale in seconds; no z-scoring or additional smoothing.\n'
        'Both figures preserve the exact variance_row_order.csv from the original separated-condition '
        'figures. This is the prior average within-condition timing-variance order, not a new pooled '
        'variance ranking. Anatomy and cell labels retain their original colors. The probability '
        'strip shows the central trial chosen-side scheduled probability, unsmoothed, mapped through '
        'the canonical audited trial table; it is not the observed reward outcome or window average.\n'
        'Because conditions are mixed, apparent changes can include both changes within conditions '
        'and changes in the local mixture of trial types.\n')
    print(f'{len(units)} units; {len(trials)} chronological trials; support {trials.window_trial_count.min()}–{trials.window_trial_count.max()} trials')
    for e, event in enumerate(events):
        print(f'{event}: {np.isfinite(latency[..., e]).mean():.1%} defined peaks')
    print(f'Saved onset and offset heatmaps in {output}')


def plot(cfg, original, ordered_units, trials, latency, event, output, outcome=None, minute_range=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=tuple(cfg.figure_size))
    grid = fig.add_gridspec(2, 3, left=.065, right=.955, bottom=.20, top=.77,
                           width_ratios=[.009, .009, 1], height_ratios=[1, .035],
                           wspace=.009, hspace=.025)
    palettes = {'ccf_acronym': {'CP': '#c99419', 'ACB': '#334b62'},
                'label': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'}}
    legend = []
    for column, (field, palette) in enumerate(palettes.items()):
        codes = ordered_units[field].map({name: index for index, name in enumerate(palette)})
        if codes.isna().any():
            raise ValueError(f'Unknown metadata label: {field}')
        strip = fig.add_subplot(grid[0, column])
        strip.imshow(codes.to_numpy()[:, None], aspect='auto', origin='upper', interpolation='nearest',
                     cmap=ListedColormap(list(palette.values())), vmin=-.5, vmax=len(palette) - .5)
        strip.set_axis_off()
        legend.extend(Patch(facecolor=color, label=name) for name, color in palette.items())
    ax = fig.add_subplot(grid[0, 2])
    cmap = plt.get_cmap('RdBu_r').copy()
    if outcome is not None:
        cmap = LinearSegmentedColormap.from_list('blue_green_red', [
            (0., cmap(0.)), (.25, cmap(.25)), (.5, '#39ff14'),
            (.75, cmap(.75)), (1., cmap(1.))])
    cmap.set_bad('#cccccc')
    n, u = len(trials), len(ordered_units)
    norm = Normalize(original.response_start_s, original.response_stop_s)
    if minute_range is None:
        image = ax.imshow(latency, origin='upper', aspect='auto', interpolation='nearest',
                          cmap=cmap, norm=norm, extent=[.5, n + .5, u + .5, .5])
    else:
        minutes = trials.onset_s.to_numpy() / 60
        time_edges = np.r_[minute_range[0], (minutes[:-1] + minutes[1:]) / 2, minute_range[1]]
        if np.any(np.diff(time_edges) <= 0):
            raise ValueError('Zoom trials need increasing times within the requested bounds')
        image = ax.pcolormesh(time_edges, np.arange(u + 1) + .5, latency,
                             cmap=cmap, norm=norm, shading='flat', rasterized=True)
        ax.set(xlim=minute_range, ylim=(u + .5, .5))
    ax.set(yticks=np.unique(np.r_[1, np.arange(50, u, 50), u]))
    ax.yaxis.tick_right(); ax.tick_params(axis='x', bottom=False, labelbottom=False)
    ax.spines[['top', 'right']].set_visible(False)
    probability_ax = fig.add_subplot(grid[1, 2], sharex=ax)
    probabilities = trials.chosen_reward_probability.to_numpy()
    levels = np.unique(probabilities); colors = plt.get_cmap('viridis')(levels)
    probability_codes = np.searchsorted(levels, probabilities)[None]
    if minute_range is None:
        probability_ax.imshow(probability_codes, aspect='auto', interpolation='nearest',
                              cmap=ListedColormap(colors), vmin=-.5, vmax=len(levels)-.5,
                              extent=[.5, n + .5, 0, 1])
    else:
        probability_ax.pcolormesh(time_edges, [0, 1], probability_codes,
                                 cmap=ListedColormap(colors), vmin=-.5, vmax=len(levels)-.5,
                                 shading='flat', rasterized=True)
    trial_label = ('Trial across all choice/outcome types (first → last)' if outcome is None
                   else f'{outcome.title()} trial · left/right pooled (first → last)')
    probability_ax.set(yticks=[], xticks=np.unique(np.r_[1, np.arange(50, n, 50), n]), xlabel=trial_label)
    if minute_range is not None:
        probability_ax.set(xticks=np.arange(np.ceil(minute_range[0]), minute_range[1] + .01),
                           xlabel='Recording time (min) · trial columns positioned by bout-onset time')
        probability_ax.set_xlim(minute_range)
    probability_ax.xaxis.labelpad = 12
    probability_ax.spines[:].set_visible(False)
    outcome_title = '' if outcome is None else f'{outcome.title()} · '
    window_label = 'across trial types' if outcome is None else 'within outcome; left/right pooled'
    fig.suptitle(f'December 10 · {outcome_title}Peak firing time relative to bout {event}', fontsize=21, y=.97)
    detail = f'{u} CP/ACB units · {n} included trials · Rolling {cfg.rolling_trials}-trial windows {window_label}'
    if minute_range is not None:
        detail = f'Rows 1–{u} · Minutes {minute_range[0]:g}–{minute_range[1]:g} · {n} trials · Existing five-trial estimates'
    fig.text(.51, .913, detail,
             ha='center', fontsize=13)
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.51, .88), ncol=5, frameon=False)
    fig.legend(handles=[Patch(facecolor=color, label=f'{level:g}') for level, color in zip(levels, colors)],
               title='Reward probability · chosen side', loc='upper center', bbox_to_anchor=(.51, .835),
               ncol=len(levels), frameon=False, fontsize=10, title_fontsize=11)
    fig.supylabel('Neuron rank · original shared variance order', x=.025, y=.49, fontsize=13)
    cax = fig.add_axes([.28, .085, .46, .021])
    bar = fig.colorbar(image, cax=cax, orientation='horizontal', ticks=[-.5, -.25, 0, .25, .5])
    bar.set_label(f'Peak firing time relative to {event} (s) · before ← 0 → after', fontsize=11)
    footer = 'Gray: no unique peak. Edge values may indicate a maximum beyond the search window.'
    fig.text(.51, .024, footer, ha='center', fontsize=10, color='#555')
    suffix = 'all_trials' if outcome is None else outcome
    if minute_range is not None:
        suffix += f'_rows1-{u}_{minute_range[0]:g}-{minute_range[1]:g}min'
    fig.savefig(output / f'bout_{event}_peak_timing_{suffix}.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)


def run_by_outcome(cfg):
    """Split by actual outcome before averaging; compare offset timing with choices pooled."""
    source, pooled = Path(cfg.source), Path(cfg.output)
    output = pooled / 'by_outcome'
    if int(cfg.rolling_trials) != 5:
        output = output / f'rolling_{cfg.rolling_trials}trials'
    original = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(Path(original.source) / 'units.csv')
    trials = pd.read_csv(pooled / 'trials.csv')
    raw_trials = pd.read_csv(source / 'trials.csv')
    np.testing.assert_array_equal(trials[['trial_index', 'condition', 'onset_s']],
                                  raw_trials[['trial_index', 'condition', 'onset_s']])
    order_table = pd.read_csv(pooled / 'row_order.csv')
    order = pd.Index(units.id).get_indexer(order_table.id)
    if (order < 0).any() or len(np.unique(order)) != len(units):
        raise ValueError('Invalid shared row order')
    with np.load(source / 'cache/peak_timing.npz') as cache:
        np.testing.assert_array_equal(units.id, cache['unit_ids'])
        rates, offsets, events = cache['trial_rate_hz'], cache['offsets_s'], cache['event_types']
    if len(rates) != len(trials) or not trials.onset_s.is_monotonic_increasing:
        raise ValueError('Cached firing curves and trial sequence differ')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    order_table.to_csv(output / 'row_order.csv', index=False)
    saved_cfg = OmegaConf.merge(cfg, {'output': str(output), 'grouping': 'outcome', 'plotted_event': 'offset'})
    OmegaConf.save(saved_cfg, output / 'config.yaml')
    summaries = []
    offset_index = int(np.flatnonzero(events == 'offset')[0])
    for outcome, suffix in [('rewarded', '_reward'), ('omission', '_omission')]:
        selected = trials.condition.str.endswith(suffix).to_numpy()
        group = trials.loc[selected].copy().reset_index(drop=True)
        latency, boundary, bounds = pool_peak_times(rates[selected], offsets,
            int(cfg.rolling_trials), int(cfg.minimum_trials))
        group['outcome_trial'] = np.arange(1, len(group) + 1)
        group['window_first_trial'] = bounds[:, 0] + 1
        group['window_last_trial'] = bounds[:, 1]
        group['window_trial_count'] = bounds[:, 1] - bounds[:, 0]
        group.to_csv(output / f'{outcome}_trials.csv', index=False)
        np.savez_compressed(output / 'cache' / f'{outcome}_peak_timing.npz',
            latency_s=latency, boundary_peak=boundary, unit_ids=units.id.to_numpy(),
            trial_index=group.trial_index.to_numpy(), event_types=events, offsets_s=offsets, row_order=order)
        plot(cfg, original, units.iloc[order], group, latency[order, :, offset_index],
             'offset', output, outcome=outcome)
        for name, rows in [('all_neurons', order), ('lower_half', order[len(order)//2:])]:
            full_windows = group.window_trial_count.eq(int(cfg.rolling_trials)).to_numpy()
            values = latency[rows][:, full_windows, offset_index]
            finite = np.isfinite(values)
            summaries.append(dict(outcome=outcome, group=name, trials=len(group), units=len(rows),
                defined_fraction=finite.mean(), mean_peak_ms=np.nanmean(values)*1000,
                fraction_after_offset=(values[finite] > 0).mean()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'descriptive_summary.csv', index=False)
    (output / 'methods.txt').write_text(
        f'Source: {source}/cache/peak_timing.npz, trial_rate_hz.\n'
        'Separate actual rewarded and omission trials before computing the rolling response; '
        'pool left/right choices within each outcome and retain chronological order. '
        'Use all 318 ACB/CP units in the exact previous variance-based order for both figures. '
        'X-axis is trial rank within the outcome, so matching x positions across figures '
        'are not necessarily matching recording times. Original pooled-trial rank and '
        'source trial IDs are saved in each trial table.\n'
        f'Average firing curves over centered {cfg.rolling_trials}-trial windows within each '
        f'outcome, truncated at edges to at least {cfg.minimum_trials} trials, then locate '
        'the peak. Even-length windows have one more preceding than following trial: '
        '10 uses five preceding, current, four following; 2 uses preceding and current; '
        '1 uses the current trial alone. Do not simply select columns from the mixed-outcome smoothed heatmap. '
        'Multiple bouts were averaged within each trial in the source cache.\n'
        f'Retain {original.bin_size_s:g}-s bins, Gaussian sigma {original.smooth_sigma_s:g} s, '
        'the -0.5 to +0.5 s search interval, undefined-peak handling and boundary maxima. '
        'Color scale is shared, linear seconds: blue before offset, bright green at zero, red after offset. Gray means no unique peak. '
        'The bar shows central-trial chosen-side scheduled reward probability, not outcome.\n'
        f'The summary pools defined neuron-window estimates from full {cfg.rolling_trials}-trial windows; '
        'it is descriptive, with overlapping windows and potentially different support '
        'between outcomes. No significance test or causal interpretation is assigned. '
        'Peak timing does not imply firing occurs exclusively before or after the event.\n')
    print(summary.to_string(index=False))
    print(f'Saved rewarded and omission offset figures in {output}')


def plot_outcome_zoom(cfg, minute_range):
    """Crop cached outcome estimates; do not recompute windows at zoom boundaries."""
    start, stop = map(float, minute_range)
    if start >= stop:
        raise ValueError('Zoom start must precede stop')
    original = OmegaConf.load(Path(cfg.source) / 'config.yaml')
    units = pd.read_csv(Path(original.source) / 'units.csv')
    root = Path(cfg.output) / 'by_outcome'
    output = root / 'zoom'
    output.mkdir(exist_ok=True)
    for outcome in ['rewarded', 'omission']:
        trials = pd.read_csv(root / f'{outcome}_trials.csv')
        keep = trials.onset_s.between(start * 60, stop * 60).to_numpy()
        if keep.sum() < 2:
            raise ValueError(f'Not enough {outcome} trials in requested interval')
        with np.load(root / 'cache' / f'{outcome}_peak_timing.npz') as cache:
            np.testing.assert_array_equal(cache['trial_index'], trials.trial_index)
            order = cache['row_order']
            event_index = int(np.flatnonzero(cache['event_types'] == 'offset')[0])
            latency = cache['latency_s'][order][:, keep, event_index]
        plot(cfg, original, units.iloc[order], trials.loc[keep], latency, 'offset', output,
             outcome=outcome, minute_range=(start, stop))
        print(f'{outcome}: {len(order)} rows, {keep.sum()} trials, {start:g}–{stop:g} min')
    (output / 'methods.txt').write_text(
        f'Zoom to original shared-order rows 1–{len(units)}, recording minutes {start:g}–{stop:g}. '
        'Select central trials by their earliest bout onset relative to recording origin. '
        'Use the existing within-outcome five-trial latency cache without recomputation: windows '
        'at zoom boundaries may include trials outside the displayed interval. '
        'X-axis is actual recording time, not equal trial spacing; cell edges lie halfway '
        'between adjacent displayed trial onset times, with outer edges at the zoom bounds. '
        'Colors are discrete trial estimates, not temporally interpolated data. '
        'Left/right pooled; shared neuron order and blue/bright-green/red scale retained.\n')
