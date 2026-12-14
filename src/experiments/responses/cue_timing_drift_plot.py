"""Population timing trajectories and chronological trial examples."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.responses.cue_timing_drift import GROUPS

PALETTE = ['#448e94', '#4476b7', '#d0813c', '#9862a9', '#a4a8ae']


def timing_trajectory_order(timing):
    """Order similar timing changes together without filling missing display values.

    Distance is RMS difference between median-centered trajectories on shared
    windows, plus 0.25 times their median-latency difference and 0.15 seconds
    times the fraction of mismatched missing windows. Pairs with no overlap
    use the median observed shape distance. Completely flat/missing rows go last.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    available = np.isfinite(timing)
    active = np.flatnonzero(available.any(1))
    empty = np.flatnonzero(~available.any(1))
    if len(active) < 2:
        return np.r_[active, empty]
    values = timing[active]
    masks = available[active]
    medians = np.nanmedian(values, axis=1)
    centered = values - medians[:, None]
    shapes = np.full((len(active), len(active)), np.nan)
    for i in range(len(active)):
        shared = masks[i] & masks
        counts = shared.sum(1)
        squared = np.where(shared, (centered[i] - centered) ** 2, 0).sum(1)
        shapes[i] = np.sqrt(np.divide(squared, counts, out=np.full(len(active), np.nan), where=counts > 0))
    fallback = np.nanmedian(shapes[np.triu_indices(len(active), 1)])
    if not np.isfinite(fallback):
        fallback = .5
    distance = np.nan_to_num(shapes, nan=fallback)
    distance += .25 * abs(medians[:, None] - medians[None, :])
    distance += .15 * np.mean(masks[:, None, :] != masks[None, :, :], axis=2)
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=True), method='average', optimal_ordering=True))
    # The tree can be flipped without changing adjacency; orient its ends by median timing.
    if medians[order[0]] > medians[order[-1]]:
        order = order[::-1]
    before = np.mean(distance[np.arange(len(active) - 1), np.arange(1, len(active))])
    after = np.mean(distance[order[:-1], order[1:]])
    print(f'Trajectory ordering: mean adjacent distance {before:.3f} → {after:.3f}; '
          f'{len(empty)} flat rows retained at bottom', flush=True)
    return np.r_[active[order], empty]


def plot(cfg, units, trials, counts, edges, arrays, support, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    output = Path(cfg.output)
    main = metrics.loc[metrics.dominant].copy()
    main['group_order'] = main.group.map({g: i for i, g in enumerate(GROUPS)})
    main = main.sort_values(['group_order', 'median_latency_s', 'unit_id']).reset_index(drop=True)
    order = main.unit_index.to_numpy(int)
    polarity = arrays['dominant'][order]
    latency = arrays['latency'][polarity, order]
    good = arrays['resolvable'][polarity, order]
    shown = np.where(good, latency, np.nan)
    medians = main.median_latency_s.to_numpy()
    relative = shown - medians[:, None]
    times = support.center_min.to_numpy()
    half_step = cfg.step_s / 120
    extent = [times[0] - half_step, times[-1] + half_step, len(units), 0]
    sequential = plt.get_cmap('viridis').copy()
    sequential.set_bad('#dddddd')
    diverging = plt.get_cmap('RdBu_r').copy()
    diverging.set_bad('#dddddd')
    for name, values, titles, limits, cmaps in [
        ('population_timing.png', [shown, relative],
         ['Dominant response time after cue', 'Timing change from each unit’s median'],
         [(0, cfg.search_s[1]), (-.6, .6)], [sequential, diverging]),
        ('peak_and_trough_timing.png',
         [np.where(arrays['resolvable'][d, order], arrays['latency'][d, order], np.nan) for d in [0, 1]],
         ['Firing increase: peak time', 'Firing decrease: trough time'],
         [(0, cfg.search_s[1])] * 2, [sequential, sequential]),
        ('all_estimated_peak_and_trough_times.png',
         [np.where(arrays['amplitude'][d, order] > 0, arrays['latency'][d, order], np.nan) for d in [0, 1]],
         ['All estimated peak times · includes uncertain estimates', 'All estimated trough times · includes uncertain estimates'],
         [(0, cfg.search_s[1])] * 2, [sequential, sequential])]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 12), sharey=True)
        for k, (ax, value, title, limit, cmap) in enumerate(zip(axes, values, titles, limits, cmaps)):
            im = ax.imshow(value, aspect='auto', interpolation='nearest', extent=extent,
                           cmap=cmap, vmin=limit[0], vmax=limit[1])
            ax.set(title=title, xlabel='Recording time (min)', xlim=(0, cfg.window_s/60 + support.start_min.iloc[-1]))
            fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.035, pad=.055,
                         label='Seconds relative to unit median' if k == 1 and name == 'population_timing.png' else 'Seconds after go cue',
                         extend='both' if k == 1 and name == 'population_timing.png' else 'neither')
        ticks, labels = [], []
        offset = 0
        for group, color in zip(GROUPS, PALETTE):
            n = int(main.group.eq(group).sum())
            if not n:
                continue
            ticks.append(offset + n / 2)
            labels.append(group.replace(' / ', ' /\n') + f'\n(n={n})')
            for ax in axes:
                ax.axhline(offset, color='white', lw=1)
                ax.plot([extent[0] - .7] * 2, [offset, offset + n], color=color, lw=5, clip_on=False)
            offset += n
        # Small groups need displaced labels with leaders, rather than overlapping ticks.
        label_positions = np.asarray(ticks, dtype=float).copy()
        for j in range(1, len(label_positions)):
            label_positions[j] = max(label_positions[j], label_positions[j - 1] + 22)
        axes[0].set_yticks([])
        for actual, position, label in zip(ticks, label_positions, labels):
            axes[0].text(-.04, position, label, transform=axes[0].get_yaxis_transform(),
                         ha='right', va='center', fontsize=9)
            axes[0].plot([-.03, -.005], [position, actual], transform=axes[0].get_yaxis_transform(),
                         color='#999999', lw=.7, clip_on=False)
        axes[0].set_ylabel('One row per unit · same order in both panels')
        axes[0].yaxis.set_label_coords(-.43, .5)
        fig.suptitle(f'December 10 · All {len(units)} CP/ACB units · Cue-response timing across the session', fontsize=16)
        note = ('All estimated positive peaks / negative troughs are shown, including weak or ambiguous responses; gray = no corresponding signed extremum.\n'
                'This unfiltered view can contain noisy jumps. Group assignments still use the uncertainty-filtered estimates.'
                if name == 'all_estimated_peak_and_trough_times.png' else
                '10-min windows every 5 min; 150-ms smoothing; gray = weak, ambiguous, or boundary-limited timing.\n'
                'Groups use a fixed dominant response polarity per unit. They are descriptive categories, not discovered biological clusters.')
        fig.text(.23, .025, note, fontsize=9)
        fig.subplots_adjust(left=.23, right=.98, top=.92, bottom=.13, wspace=.13)
        fig.savefig(output / name, dpi=180)
        plt.close(fig)
    main.to_csv(output / 'population_row_order.csv', index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, group, color in zip(axes.ravel(), GROUPS[:4], PALETTE[:4]):
        selected = main.loc[main.group.eq(group)]
        for row in selected.itertuples():
            u = row.unit_index
            d = arrays['dominant'][u]
            values = np.where(arrays['resolvable'][d, u], arrays['latency'][d, u] - row.median_latency_s, np.nan)
            ax.plot(times, values, color=color, lw=.8, alpha=.18)
        indices = np.flatnonzero(main.group.eq(group))
        if len(indices):
            values = relative[indices]
            median = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in values.T])
            ax.plot(times, median, color=color, lw=3)
        ax.axhline(0, color='#888888', lw=.8)
        ax.set(title=f'{group} · {len(selected)} units', xlabel='Recording time (min)',
               ylabel='Change from unit median (s)')
    fig.suptitle('Observed timing trajectories · thin lines: units; thick lines: group median', fontsize=15)
    fig.text(.08, .02, 'No temporal interpolation. Only locally resolvable estimates shown; adjacent windows share trials. Categories describe timing, not statistical significance.', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .94))
    fig.savefig(output / 'timing_group_trajectories.png', dpi=180)
    plt.close(fig)

    examples = []
    for group in GROUPS[:4]:
        candidates = main.loc[main.group.eq(group)].copy()
        if not len(candidates):
            continue
        if group == 'Approximately stable' and candidates.unit_id.eq(344).any():
            chosen = candidates.loc[candidates.unit_id.eq(344)].iloc[0]
        else:
            candidates['example_score'] = candidates.resolved_windows * np.log1p(candidates.median_response_hz)
            if group in ['Shifts earlier', 'Shifts later']:
                candidates['example_score'] *= candidates.trend_r2.clip(lower=0) * candidates.timing_spread_s
            chosen = candidates.sort_values('example_score', ascending=False).iloc[0]
        examples.append(chosen.to_dict())
    examples = pd.DataFrame(examples)
    examples.to_csv(output / 'examples.csv', index=False)
    plot_examples(cfg, units, trials, counts, edges, arrays, support, examples, output)
    plot_unit344(cfg, units, arrays, support, metrics, output)
    plot_all_estimates(cfg, units, arrays, support, metrics)


def plot_all_estimates(cfg, units, arrays, support, metrics):
    """Keep all non-flat timing estimates visible, irrespective of support thresholds."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    output = Path(cfg.output)
    main = metrics.loc[metrics.dominant].set_index('unit_index')
    remaining = main.index[main.group.eq('Limited timing support')].to_numpy(int)
    times = support.center_min.to_numpy()
    half_step = cfg.step_s / 120
    for name, indices in [('remaining175_all_estimates', remaining),
                          ('population_all_estimates', np.arange(len(units)))]:
        # Start deterministically, then order by response-timing trajectory similarity.
        subset = units.iloc[indices].copy()
        subset['unit_index'] = indices
        subset = subset.sort_values(['ccf_acronym', 'ccf_dv', 'id']).reset_index(drop=True)
        indices = subset.unit_index.to_numpy(int)
        direction = arrays['dominant'][indices]
        raw_timing = arrays['latency'][direction, indices].copy()
        profiles = arrays['local_profiles'][:, indices].transpose(1, 0, 2)
        # A flat curve has no identifiable extremum: argmax would arbitrarily return its first bin.
        nonflat = np.isfinite(profiles).all(2) & (np.ptp(profiles, axis=2) > 1e-7)
        raw_timing[~nonflat] = np.nan
        order = timing_trajectory_order(raw_timing)
        subset = subset.iloc[order].reset_index(drop=True)
        indices = indices[order]
        direction = direction[order]
        raw_timing = raw_timing[order]
        nonflat = nonflat[order]
        name += '_trajectory_order'
        median = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in raw_timing])
        timing_change = raw_timing - median[:, None]
        signed_amplitude = arrays['amplitude'][direction, indices] * np.where(direction == 0, 1, -1)[:, None]
        subset['response_tracked'] = np.where(direction == 0, 'peak', 'trough')
        subset['display_row'] = np.arange(len(subset))
        subset['shown_windows'] = nonflat.sum(1)
        subset.to_csv(output / f'{name}_rows.csv', index=False)
        extent = [times[0] - half_step, times[-1] + half_step, len(subset), 0]
        sequential = plt.get_cmap('viridis').copy()
        diverging = plt.get_cmap('RdBu_r').copy()
        sequential.set_bad('#dddddd')
        diverging.set_bad('#dddddd')
        amplitude_max = max(1., float(np.nanmax(abs(signed_amplitude))))
        norm = SymLogNorm(linthresh=.5, vmin=-amplitude_max, vmax=amplitude_max)
        fig, axes = plt.subplots(1, 3, figsize=(16, 18 if len(subset) < 200 else 15), sharey=True)
        images = [axes[0].imshow(raw_timing, aspect='auto', interpolation='nearest', extent=extent,
                                 cmap=sequential, vmin=0, vmax=cfg.search_s[1]),
                  axes[1].imshow(timing_change, aspect='auto', interpolation='nearest', extent=extent,
                                 cmap=diverging, vmin=-1, vmax=1),
                  axes[2].imshow(signed_amplitude, aspect='auto', interpolation='nearest', extent=extent,
                                 cmap=diverging, norm=norm)]
        for ax, title, im, label in zip(axes,
                ['Time of selected peak / trough', 'Timing change from unit median', 'Firing change at that time'], images,
                ['Seconds after cue', 'Seconds relative to unit median', 'Change from precue rate (Hz; symmetric-log colors)']):
            ax.set(title=title, xlabel='Recording time (min)', xlim=(0, support.stop_min.max()))
            bar = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.025, pad=.035, label=label,
                               extend='both' if ax is axes[1] else 'neither')
            if ax is axes[2]:
                ticks = [v for v in [-100, -10, -1, 0, 1, 10, 100] if abs(v) <= amplitude_max]
                bar.set_ticks(ticks, labels=[str(v) for v in ticks])
            ax.spines[['top', 'right']].set_visible(False)
        stride = 1 if len(subset) < 200 else 8
        ticks = np.arange(0, len(subset), stride)
        labels = [f'{subset.ccf_acronym.iloc[i]} {subset.id.iloc[i]} '
                  f'{"↑" if direction[i] == 0 else "↓"}' for i in ticks]
        axes[0].set_yticks(ticks + .5, labels, fontsize=5.5 if stride == 1 else 8)
        axes[0].set_ylabel('Units ordered by timing trajectory · ↑ peak / ↓ trough')
        for ax in axes[1:]:
            ax.tick_params(axis='y', left=False)
        empty_start = np.flatnonzero(~nonflat.any(1))
        if len(empty_start):
            for ax in axes:
                ax.axhline(empty_start[0], color='#999999', lw=1)
        title = (f'The remaining {len(subset)} units · All estimated cue-relative timings'
                 if name.startswith('remaining') else f'All {len(subset)} units · All estimated cue-relative timings')
        fig.suptitle('December 10 · ' + title + '\nOrdered by similarity of timing trajectories', fontsize=16, y=.975)
        fig.text(.09, .025, 'Same units, estimates, and colors; only row order changed. Hierarchical ordering emphasizes similar changes over time, with a smaller weight on absolute latency.\n'
                 'No uncertainty or response-strength filtering. Gray timing cells indicate flat/missing profiles; no values are interpolated. Fully flat rows remain at the bottom.\n'
                 'The same order is used in all three panels. Ordering reveals similarities by construction; it does not establish discrete biological clusters.', fontsize=9)
        fig.subplots_adjust(left=.09, right=.99, top=.91, bottom=.105, wspace=.13)
        fig.savefig(output / f'{name}.png', dpi=180)
        plt.close(fig)
        print(f'{name}: {len(subset)} units; {nonflat.sum()}/{nonflat.size} timing estimates shown; '
              f'{(~nonflat).sum()} flat/missing profiles', flush=True)


def plot_examples(cfg, units, trials, counts, edges, arrays, support, examples, output):
    import matplotlib.pyplot as plt

    n = len(trials)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), sharex=True, sharey=True)
    for ax, (_, example) in zip(axes.ravel(), examples.iterrows()):
        u = int(example.unit_index)
        d = arrays['dominant'][u]
        rates = counts[u] / cfg.bin_size_s
        upper = max(float(np.quantile(rates, .99)), 1 / cfg.bin_size_s)
        im = ax.imshow(rates, aspect='auto', interpolation='nearest', cmap='magma', vmin=0, vmax=upper,
                       extent=[edges[0], edges[-1], n, 0])
        cue_times = trials.goCue_start_time.to_numpy() / 60
        rows = np.interp(support.center_min, cue_times, np.arange(n) + .5)
        good = arrays['resolvable'][d, u]
        # Estimates are over a local collection of trials; dots sit at each window center.
        ax.hlines(rows[good], arrays['timing_low'][d, u, good], arrays['timing_high'][d, u, good],
                  color='#5de5e0', lw=1.1)
        ax.scatter(arrays['latency'][d, u, good], rows[good], color='#5de5e0', s=14)
        ax.axvline(0, color='white', ls='--', lw=.8, alpha=.8)
        ax.set(xlim=(-1, 2), title=f'{example.group}\n{example.region} unit {example.unit_id} · {example.sorting.upper()} · '
               f'{example.response} · slope {example.slope_ms_per_min:+.1f} ms/min',
               xlabel='Time from go cue (s)', ylabel='Trial (chronological order)')
        tick_rows = np.array([0, 99, 199, 299, 399, 499, n - 1])
        tick_rows = np.unique(tick_rows[tick_rows < n])
        ax.set_yticks(tick_rows + .5, tick_rows + 1)
        fig.colorbar(im, ax=ax, fraction=.035, pad=.025, label='Firing rate (Hz)', extend='max')
        pd.DataFrame({'center_min': support.center_min, 'display_trial': rows,
                      'latency_s': arrays['latency'][d, u], 'resolved': good}).to_csv(output / f'example_unit{example.unit_id}_timing.csv', index=False)
    for ax in axes.ravel()[len(examples):]:
        ax.set_visible(False)
    fig.suptitle('Examples from timing groups · individual trials, without temporal smoothing', fontsize=16)
    fig.text(.08, .02, 'Cyan dots: local peak/trough estimates; horizontal bars: 90% trial-bootstrap intervals. Each estimate pools 10 min of trials.\n'
             'Color limits are per unit (99th percentile); cyan overlays use 150-ms-smoothed averages. Examples were selected on these same data.', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .945))
    fig.savefig(output / 'timing_group_trial_examples.png', dpi=180)
    plt.close(fig)


def plot_unit344(cfg, units, arrays, support, metrics, output):
    import matplotlib.pyplot as plt

    ids = np.flatnonzero(units.id.eq(344))
    if not len(ids):
        return
    u = ids[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, d, name, color in zip(axes, [0, 1], ['Rebound peak', 'Suppression trough'], ['#b77735', '#467eaa']):
        good = arrays['resolvable'][d, u]
        time = support.center_min.to_numpy()
        ax.fill_between(time, arrays['timing_low'][d, u], arrays['timing_high'][d, u], color=color, alpha=.2)
        ax.plot(time, arrays['latency'][d, u], color=color, lw=1.5)
        ax.scatter(time[good], arrays['latency'][d, u, good], color=color, s=30)
        ax.scatter(time[~good], arrays['latency'][d, u, ~good], facecolors='none', edgecolors=color, s=30)
        row = metrics.loc[metrics.unit_id.eq(344) & metrics.response.eq('peak' if d == 0 else 'trough')].iloc[0]
        ax.set(title=f'{name} · {row.group}\nSlope {row.slope_ms_per_min:+.1f} ms/min',
               xlabel='Recording time (min)', ylabel='Time after cue (s)', ylim=(0, 1.5))
    fig.suptitle('CP unit 344 · its pause and rebound have separate timing', fontsize=15)
    fig.text(.08, .02, 'Shading: 90% trial-bootstrap timing intervals; open dots: timing did not meet the display-support criterion. Overlapping 10-min windows.', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .9))
    fig.savefig(output / 'unit344_peak_and_trough.png', dpi=180)
    plt.close(fig)
