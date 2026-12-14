"""Condition-specific timing groups and examples in the original lag profiles."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.patches import Patch

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.lick_timing_cluster_patterns import finite_median

TITLES = ['LEFT · REWARD', 'LEFT · OMISSION', 'RIGHT · REWARD', 'RIGHT · OMISSION']


def plot(cfg, units, lag, signed_r, boundary, starts, stops, profiles, lags, membership, summaries, neighbors, changes):
    output = Path(cfg.output)
    centers = (starts + stops) / 120
    half_step = np.median(np.diff(centers)) / 2
    extent_x = [centers[0] - half_step, centers[-1] + half_step]
    end_min = float(np.ceil(stops[-1] / 60 / 15) * 15)
    time_ticks = np.arange(0, end_min + 1, 15)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dddddd')
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), sharex=True)
    cell_names = ['D1', 'D2', 'Unlabeled']
    cell_colors = ['#7b3294', '#008837', '#bdbdbd']
    region_names = ['CP', 'ACB']
    region_colors = ['#c99419', '#334b62']
    lag_norm = SymLogNorm(linthresh=float(np.median(np.diff(lags))), vmin=-1, vmax=1, base=10)
    minimum_median_lag = cfg.get('plot_minimum_median_abs_lag_s')
    keep_fraction = float(cfg.get('plot_top_correlation_fraction', 1.0))
    if not 0 < keep_fraction <= 1:
        raise ValueError('Correlation retention fraction must be in (0, 1]')
    for c, ax in enumerate(axes.ravel()):
        part = membership.loc[membership.condition.eq(CONDITIONS[c]) & membership.cluster.ge(0)].copy()
        if minimum_median_lag is not None:
            typical_lag = np.nanmedian(np.abs(lag[c, part.unit_index.to_numpy()]), axis=1)
            original_count = len(part)
            part = part.loc[typical_lag > minimum_median_lag].copy()
            print(f'{CONDITIONS[c]}: showing {len(part)}/{original_count} rows after median absolute lag filter')
        part['sort_cluster'] = np.where(part.cluster.eq(0), 999, part.cluster)
        part['sort_region'] = part.region.map({name: i for i, name in enumerate(region_names)})
        if part.sort_region.isna().any():
            raise ValueError('Unexpected regions in timing figure')
        candidate_ids = part.unit_index.to_numpy()
        valid_r = np.where(np.isfinite(lag[c, candidate_ids]), signed_r[c, candidate_ids], np.nan)
        part['median_signed_r'] = np.nanmedian(valid_r, axis=1)
        part = part.sort_values(['sort_cluster', 'median_signed_r', 'order'])
        if keep_fraction < 1:
            retained = []
            for group, rows in part.groupby('cluster', sort=False):
                count = int(np.ceil(len(rows) * keep_fraction))
                retained.extend(rows.index[-count:])
                print(f'{CONDITIONS[c]} C{group}: keeping {count}/{len(rows)} by signed correlation')
            part = part.loc[retained]
        ids = part.unit_index.to_numpy()
        cell_labels = units.iloc[ids]['label']
        if not cell_labels.isin(cell_names).all():
            raise ValueError('Unexpected cell labels in timing figure')
        cell_codes = cell_labels.map({name: i for i, name in enumerate(cell_names)}).to_numpy()
        strip = ax.inset_axes([-.045, 0, .025, 1])
        strip.imshow(cell_codes[:, None], aspect='auto', interpolation='nearest',
                     cmap=ListedColormap(cell_colors), vmin=-.5, vmax=2.5,
                     extent=[0, 1, len(ids), 0])
        strip.set(xticks=[], yticks=[])
        for spine in strip.spines.values():
            spine.set_visible(False)
        region_strip = ax.inset_axes([-.08, 0, .025, 1])
        region_strip.imshow(part.sort_region.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                            cmap=ListedColormap(region_colors), vmin=-.5, vmax=1.5,
                            extent=[0, 1, len(ids), 0])
        region_strip.set(xticks=[], yticks=[])
        for spine in region_strip.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis='y', pad=43, length=0)
        im = ax.imshow(lag[c, ids], aspect='auto', interpolation='nearest', cmap=cmap, norm=lag_norm,
                       extent=[*extent_x, len(ids), 0])
        group_ticks, group_labels = [], []
        for group in part.cluster.unique():
            positions = np.flatnonzero(part.cluster.to_numpy() == group)
            start, stop = positions[0], positions[-1] + 1
            group_ticks.append((start + stop) / 2)
            group_labels.append(f'C{group}\nn={len(positions)}' if group else f'Small\nn={len(positions)}')
            if start:
                ax.axhline(start, color='black', lw=1)
        # Boundary triangles flag clipped latencies; dots flag negative correlations.
        rows, columns = np.where(boundary[c, ids])
        ax.scatter(centers[columns], rows + .5, marker='^', s=5, color='black', alpha=.5)
        rows, columns = np.where(np.isfinite(lag[c, ids]) & (signed_r[c, ids] < 0))
        ax.scatter(centers[columns], rows + .5, marker='.', s=4, color='black', alpha=.65)
        ax.set(yticks=group_ticks, yticklabels=group_labels, xlim=(0, end_min), xticks=time_ticks,
               title=f'{TITLES[c]} · {len(ids)} shown units', xlabel='Recording time (min)',
               ylabel='Units grouped independently in this condition')
    fig.subplots_adjust(left=.12, right=.88, top=.9, bottom=.15, hspace=.25, wspace=.38)
    color_axis = fig.add_axes([.91, .27, .016, .47])
    ticks = [-1, -.5, -.2, -.1, -.05, 0, .05, .1, .2, .5, 1]
    colorbar = fig.colorbar(im, cax=color_axis, ticks=ticks,
                           label='Peak lag (s) · symmetric log color scale')
    colorbar.ax.set_yticklabels([f'{tick:g}' for tick in ticks])
    session_title = cfg.recording.split('/')[0] + ' · ' + cfg.recording.split('/')[1][:10]
    fig.suptitle(session_title + ' · Groups of units with similar lick-relative timing over time', fontsize=18)
    fig.legend(handles=[Patch(facecolor=color, label=name)
                        for name, color in zip(region_names + cell_names, region_colors + cell_colors)],
               loc='upper center', bbox_to_anchor=(.5, .958), ncol=5, frameon=False,
               title='Within each cluster: median signed peak correlation, negative → positive (top → bottom)')
    fig.text(.1, .04, f'Each row is one unit. Gray = weak/undefined correlation or insufficient trials; |r| ≥ {cfg.minimum_abs_r}.\n'
             'Triangles: peaks reach ±1-s search boundary. Dots: negative correlation. Cluster numbers are independent across panels.\n'
             f'{cfg.window_s / 60:g}-min windows every {cfg.step_s / 60:g} min. Symmetric log colors; linear within ±50 ms. Positive lag = neural follow; negative = neural lead.', fontsize=10)
    if minimum_median_lag is not None:
        fig.text(.1, .02, f'Row filter: median |peak lag| > {minimum_median_lag:g} s; top {keep_fraction:.0%} by median signed r within each cluster (rounded up). Clusters retained.', fontsize=10)
    filename = 'condition_timing_clusters_nonzero.png' if minimum_median_lag is not None else 'condition_timing_clusters.png'
    if keep_fraction < 1:
        filename = filename.replace('.png', '_top_correlation.png')
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, sharey=True)
    palette = plt.get_cmap('tab10')
    for c, ax in enumerate(axes.ravel()):
        groups = summaries.loc[summaries.condition.eq(CONDITIONS[c])]
        for group in groups.itertuples():
            ids = membership.loc[membership.condition.eq(CONDITIONS[c]) & membership.cluster.eq(group.cluster), 'unit_index'].to_numpy()
            color = palette((group.cluster - 1) % 10)
            for u in ids:
                ax.plot(centers, lag[c, u], color=color, lw=.6, alpha=.09)
            trajectory = finite_median(lag[c, ids])
            trajectory[np.isfinite(lag[c, ids]).sum(0) < 3] = np.nan
            ax.plot(centers, trajectory, '-o', ms=3, lw=2.5, color=color,
                    label=f'C{group.cluster} · n={group.units} · {group.pattern}')
        ax.axhline(0, color='#777777', lw=.8)
        ax.set(title=TITLES[c], xlim=(0, end_min), ylim=(-1.05, 1.05), xlabel='Recording time (min)', ylabel='Peak lag (s)')
        ax.legend(fontsize=8, frameon=False, loc='best')
    fig.suptitle('Timing patterns within the discovered groups', fontsize=17)
    fig.tight_layout(rect=(0, .065, 1, .94))
    fig.text(.08, .025, 'Thick lines: group median where ≥3 units contribute. Faint lines: individual units; membership contributing at each time can change.\n'
             'These are descriptive timing groups, not biological cell types. Paired within-unit early/late changes are saved separately.', fontsize=10)
    fig.savefig(output / 'cluster_timing_patterns.png', dpi=180)
    plt.close(fig)

    if cfg.reference_unit is None:
        return
    closest = neighbors.loc[neighbors.condition.eq('all_four')].head(3)
    ids = [int(np.flatnonzero(units.id.eq(cfg.reference_unit))[0])] + closest.unit_index.astype(int).tolist()
    fig, axes = plt.subplots(4, len(ids), figsize=(4 * len(ids), 12), sharex=True, sharey=True, squeeze=False)
    half_lag = np.median(np.diff(lags)) / 2
    for column, u in enumerate(ids):
        unit = units.iloc[u]
        for c in range(4):
            ax = axes[c, column]
            im = ax.imshow(profiles[c, u].T, aspect='auto', origin='lower', interpolation='nearest', cmap=cmap,
                           vmin=-.5, vmax=.5, extent=[*extent_x, lags[0] - half_lag, lags[-1] + half_lag])
            ax.axhline(0, color='black', lw=.7)
            ax.set(xlim=(0, 75), ylim=(-1, 1), xticks=[0, 30, 60], yticks=[-1, 0, 1])
            if c == 0:
                ax.set_title(f'Unit {unit.id} · {unit.ccf_acronym} {unit.decoder_label.upper()}\n'
                             + ('Reference' if column == 0 else f'Lag RMS difference: {closest.iloc[column - 1].rms_difference_s:.2f} s'), fontsize=12)
            if column == 0:
                ax.set_ylabel(TITLES[c] + '\nLag (s)', fontsize=11)
            if c == 3:
                ax.set_xlabel('Recording time (min)')
    fig.subplots_adjust(left=.08, right=.9, bottom=.09, top=.9, wspace=.15, hspace=.17)
    color_axis = fig.add_axes([.92, .25, .013, .5])
    fig.colorbar(im, cax=color_axis, label='Adjusted Pearson r', extend='both')
    fig.suptitle(f'Other units most similar to unit {cfg.reference_unit} across all four trial types', fontsize=16)
    fig.text(.08, .025, 'Neighbors ranked by equally weighted four-condition lag differences, with ≥3 shared eligible windows in every condition.\n'
             'Original full correlation profiles shown, including weak correlations; gray = insufficient behavioral support or undefined correlation.', fontsize=10)
    fig.savefig(output / 'unit159_similar_profiles.png', dpi=180)
    plt.close(fig)

    examples = changes.loc[changes.selected_example].sort_values('example_rank').drop_duplicates('unit_index')
    ids = examples.unit_index.astype(int).to_numpy()
    fig, axes = plt.subplots(4, len(ids), figsize=(4.6 * len(ids), 12), sharex=True, sharey=True, squeeze=False)
    for column, u in enumerate(ids):
        unit = units.iloc[u]
        for c in range(4):
            ax = axes[c, column]
            im = ax.imshow(profiles[c, u].T, aspect='auto', origin='lower', interpolation='nearest', cmap=cmap,
                           vmin=-.5, vmax=.5, extent=[*extent_x, lags[0] - half_lag, lags[-1] + half_lag])
            ax.axhline(0, color='black', lw=.7)
            ax.set(xlim=(0, 75), ylim=(-1, 1), xticks=[0, 15, 30, 45, 60, 75], yticks=[-1, 0, 1])
            if c == 0:
                ax.set_title(f'Unit {unit.id} · {unit.ccf_acronym} SUA', fontsize=14)
            if column == 0:
                ax.set_ylabel(TITLES[c] + '\nLag (s)', fontsize=12)
            if c == 3:
                ax.set_xlabel('Recording time (min)')
    fig.subplots_adjust(left=.11, right=.89, bottom=.1, top=.92, wspace=.13, hspace=.17)
    color_axis = fig.add_axes([.92, .25, .015, .5])
    fig.colorbar(im, cax=color_axis, label='Adjusted Pearson r', extend='both')
    fig.suptitle('Other isolated single units with changing lick-relative timing', fontsize=17)
    fig.text(.11, .025, 'Examples selected for largest early/late median-lag changes with median r ≥0.25 and ≥3 eligible windows in both periods.\n'
             'Early: centers ≤30 min for left choices, ≤40 min for right; late: ≥45 min. These examples do not estimate prevalence.\n'
             'Positive lag = neural follow; negative = neural lead. Peaks at ±1 s are clipped by the search range.', fontsize=9)
    fig.savefig(output / 'changing_single_unit_examples.png', dpi=180)
    plt.close(fig)
