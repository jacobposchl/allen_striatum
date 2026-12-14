"""Population contrasts and diagnostics for choice-window OLS."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


TERMS = [('side', 'Choice'), ('outcome', 'Outcome'), ('interaction', 'Interaction')]
COLORS = {'Unlabeled': '#888888', 'D1': '#d17b31', 'D2': '#347eb8'}
HEMISPHERE_COLORS = {'Left': '#168c87', 'Right': '#8756a5'}


def draw_scatter(data, path):
    shown = data.loc[data.plotted]
    if shown.empty:
        raise ValueError('No valid contrast statistics to plot')
    colors = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#666666'}
    coordinates = [('ccf_ml', 'B   CCF ML', 'Rightward coordinate (mm)'),
                   ('ccf_dv', 'C   CCF DV', 'Ventral coordinate (mm)'),
                   ('ccf_ap', 'D   CCF AP', 'Posterior coordinate (mm)')]
    shuffled = shown.iloc[np.random.default_rng(0).permutation(len(shown))]
    limits = shown[['side_t', 'outcome_t']].agg(['min', 'max']).to_numpy()
    padding = np.maximum((limits[1] - limits[0]) * .07, .1)
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True,
                                 layout='constrained')
        ax = axes[0, 0]
        for label in ['Unlabeled', 'D1', 'D2']:
            part = shown.loc[shown.label.eq(label)]
            tagged = label != 'Unlabeled'
            ax.scatter(part.side_t, part.outcome_t, color=colors[label],
                       s=35 if tagged else 18, alpha=.9 if tagged else .38,
                       edgecolors='white' if tagged else 'none', linewidths=.45,
                       zorder=3 if tagged else 1)
        ax.set_title('A   Cell type', loc='left', fontsize=11)
        handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=7,
                          label=f"{'Untagged' if label == 'Unlabeled' else label} "
                                f"(n = {shown.label.eq(label).sum()})")
                   for label, color in colors.items() if shown.label.eq(label).any()]
        fig.legend(handles=handles, frameon=False, fontsize=10,
                   loc='outside upper center', ncol=3)
        for ax, (field, title, bar_label) in zip(axes.flat[1:], coordinates):
            values = shuffled[field].to_numpy(float) / 1000
            finite = np.isfinite(values)
            if not finite.any():
                raise ValueError(f'No finite anatomical coordinates for {field}')
            if (~finite).any():
                missing = shuffled.loc[~finite]
                ax.scatter(missing.side_t, missing.outcome_t, color='#bdbdbd', s=22,
                           marker='x', label=f'Missing coordinate (n = {len(missing)})')
                ax.legend(frameon=False, fontsize=9)
            present = shuffled.loc[finite]
            points = ax.scatter(present.side_t, present.outcome_t, c=values[finite],
                                cmap='viridis', s=23, linewidths=0)
            fig.colorbar(points, ax=ax, fraction=.045, pad=.025).set_label(bar_label)
            ax.set_title(title, loc='left', fontsize=11)
        for ax in axes.flat:
            ax.axhline(0, color='#888888', lw=1, ls='--', zorder=0)
            ax.axvline(0, color='#888888', lw=1, ls='--', zorder=0)
            ax.set(xlim=(limits[0, 0] - padding[0], limits[1, 0] + padding[0]),
                   ylim=(limits[0, 1] - padding[1], limits[1, 1] + padding[1]))
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)
        for ax in axes[-1, :]:
            ax.set_xlabel('Side contrast t-statistic\n(ipsilateral − contralateral)')
        for ax in axes[:, 0]:
            ax.set_ylabel('Outcome contrast t-statistic\n(reward − omission)')
        fig.savefig(path, dpi=180, bbox_inches='tight')
        plt.close(fig)


def scatter_types(ax, data, x, y):
    for label, color in COLORS.items():
        part = data.loc[data.label.eq(label)]
        ax.scatter(part[x], part[y], color=color, s=13 if label == 'Unlabeled' else 22,
                   alpha=.35 if label == 'Unlabeled' else .8, linewidths=0,
                   label='Untagged' if label == 'Unlabeled' else label)
    ax.axhline(0, color='.7', lw=.7, zorder=0)
    ax.axvline(0, color='.7', lw=.7, zorder=0)
    ax.grid(alpha=.12)
    ax.set_axisbelow(True)


def signed_log_axes(ax, xlimit, ylimit, linear_threshold):
    for name, limit in [('x', xlimit), ('y', ylimit)]:
        getattr(ax, f'set_{name}scale')('symlog', linthresh=linear_threshold, linscale=.5)
        getattr(ax, f'set_{name}lim')(-limit, limit)
        ticks = np.array([-30, -10, -3, -1, 0, 1, 3, 10, 30])
        getattr(ax, f'set_{name}ticks')(ticks[np.abs(ticks) < limit])
        axis = getattr(ax, f'{name}axis')
        axis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        axis.set_minor_locator(NullLocator())


def cell_type_legend(fig, data):
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=7,
                      label=f"{'Untagged' if label == 'Unlabeled' else label} (n={data.label.eq(label).sum()})")
               for label, color in COLORS.items()]
    fig.legend(handles=handles, loc='outside upper center', ncol=3, frameon=False)


def draw_t_statistics(data, path, linear_threshold=1., dpi=180, color_by_error_reduction=False):
    shown = data.loc[data.plotted]
    if shown.empty:
        raise ValueError('No finite task t-statistics to plot')
    if color_by_error_reduction:
        if not shown.cv_complete.all() or not np.isfinite(shown.cv_relative_mse_gain).all():
            raise ValueError('Prediction coloring requires complete, finite held-out performance scores')
        color_limit = max(10., 10 * np.ceil(100 * shown.cv_relative_mse_gain.abs().max() / 10))
        norm = Normalize(vmin=-color_limit, vmax=color_limit)
        cmap = LinearSegmentedColormap.from_list('prediction_error_reduction',
                                                 ['#b6373f', '#bfc5cc', '#137f88'])
    elif not shown.hemisphere.isin(HEMISPHERE_COLORS).all():
        raise ValueError('Hemisphere coloring requires known left/right hemisphere labels')
    shuffled = shown.sample(frac=1, random_state=0)
    labels = dict(TERMS)
    limit = max(1.15 * np.abs(shown[[f'{term}_t' for term, _ in TERMS]]).to_numpy().max(), 2.)
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 3, figsize=(15.6 if color_by_error_reduction else 14.5, 5.1),
                                 layout='constrained')
        for ax, (x, y) in zip(axes, [('side', 'outcome'), ('side', 'interaction'), ('outcome', 'interaction')]):
            if color_by_error_reduction:
                points = ax.scatter(shuffled[f'{x}_t'], shuffled[f'{y}_t'],
                                    c=100 * shuffled.cv_relative_mse_gain, cmap=cmap, norm=norm,
                                    s=19, linewidths=0)
            else:
                ax.scatter(shuffled[f'{x}_t'], shuffled[f'{y}_t'],
                           color=shuffled.hemisphere.map(HEMISPHERE_COLORS), s=18, alpha=.65, linewidths=0)
            ax.axhline(0, color='.7', lw=.7, zorder=0)
            ax.axvline(0, color='.7', lw=.7, zorder=0)
            ax.grid(alpha=.12)
            ax.set_axisbelow(True)
            signed_log_axes(ax, limit, limit, linear_threshold)
            ax.set(xlabel=f'{labels[x]} t-statistic (signed log)',
                   ylabel=f'{labels[y]} t-statistic (signed log)')
            ax.set_box_aspect(1)
        if color_by_error_reduction:
            bar = fig.colorbar(points, ax=axes, fraction=.023, pad=.015, shrink=.8,
                               ticks=np.linspace(-color_limit, color_limit, 7))
            bar.set_label('Held-out squared-error reduction (%)')
            bar.outline.set_visible(False)
            bar.ax.axhline(0, color='#68727d', lw=.8)
        else:
            handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=7,
                              label=f'{side} hemisphere (n={shown.hemisphere.eq(side).sum()})')
                       for side, color in HEMISPHERE_COLORS.items()]
            fig.legend(handles=handles, loc='outside upper center', ncol=2, frameon=False)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def draw_error_reduction_distributions(data, path, bin_width_percent=5., dpi=180,
                                       abs_t_thresholds=None):
    """Plot full-model error reduction, optionally selecting neurons by each term's |t|."""
    if (data.empty or not data.cv_complete.all()
            or not np.isfinite(data.cv_relative_mse_gain).all()):
        raise ValueError('Prediction distributions require complete finite scores')
    if not np.isfinite(bin_width_percent) or bin_width_percent <= 0:
        raise ValueError('Error-reduction bin width must be positive')
    values = 100 * data.cv_relative_mse_gain
    first = min(-1, int(np.floor(values.min() / bin_width_percent)))
    last = max(1, int(np.floor(values.max() / bin_width_percent)) + 1)
    edges = np.arange(first, last + 1) * bin_width_percent
    if abs_t_thresholds is None:
        thresholds, columns = [None], 1
    else:
        thresholds = np.asarray(abs_t_thresholds, dtype=float)
        if (thresholds.ndim != 1 or not len(thresholds)
                or not np.isfinite(thresholds).all() or (thresholds < 0).any()
                or (np.diff(thresholds) <= 0).any()
                or not np.isfinite(data[[f'{term}_t' for term, _ in TERMS]]).all().all()):
            raise ValueError('Term selection requires increasing nonnegative thresholds and finite t-statistics')
        columns = len(TERMS)
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        height = 4.2 if len(thresholds) == 1 else 2.35 * len(thresholds) + .6
        fig, axes = plt.subplots(len(thresholds), columns, figsize=(6.4 if columns == 1 else 13.5, height),
                                 sharex=True, sharey='row', squeeze=False, layout='constrained')
        for row, threshold in enumerate(thresholds):
            panels = ([('All neurons', values)] if threshold is None else
                      [(label, values.loc[data[f'{term}_t'].abs().gt(threshold)])
                       for term, label in TERMS])
            peak_count = 0
            for ax, (title, local) in zip(axes[row], panels):
                counts, _ = np.histogram(local, bins=edges)
                if counts.sum() != len(local):
                    raise ValueError('Error-reduction bins do not cover all selected units')
                peak_count = max(peak_count, int(counts.max()))
                ax.stairs(counts, edges, fill=True, color='#687582', alpha=.27, linewidth=0)
                ax.stairs(counts, edges, color='#687582', linewidth=1.7)
                ax.axvline(0, color='#686e75', ls='--', lw=1)
                ax.set_xlim(edges[0], edges[-1])
                if threshold is None:
                    ax.set_title(f'{title} (n={len(local)})')
                else:
                    if row == 0:
                        ax.set_title(title)
                    ax.text(.97, .92, f'n={len(local)}', transform=ax.transAxes,
                            ha='right', va='top', fontsize=10, color='#4b535c')
                ax.grid(axis='y', alpha=.12)
                ax.set_axisbelow(True)
            row_label = 'Unit count' if threshold is None else f'|t| > {threshold:g}\nUnit count'
            axes[row, 0].set(ylabel=row_label, ylim=(0, max(1, peak_count * 1.08)))
            axes[row, 0].yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        for ax in axes[-1]:
            ax.set_xlabel('Held-out error reduction (%)')
        axes[0, 0].xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def draw_group_distributions(data, path, bin_width=1., linear_threshold=1., dpi=180,
                             split_cell_types_by_region=False):
    """Plot group counts, optionally comparing tagged cell types within each region."""
    shown = data.loc[data.plotted]
    fields = [f'{term}_t' for term, _ in TERMS]
    if (shown.empty or not shown.hemisphere.isin(HEMISPHERE_COLORS).all()
            or not shown.label.isin(COLORS).all() or not shown.region.isin(['CP', 'ACB']).all()
            or not np.isfinite(shown[fields].to_numpy()).all()):
        raise ValueError('Group distributions require finite statistics and known hemisphere, cell type, and region labels')
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('Distribution bin width must be positive')
    if not np.isfinite(linear_threshold) or linear_threshold <= 0:
        raise ValueError('Signed-log threshold must be positive')
    tagged_colors = {label: COLORS[label] for label in ['D1', 'D2']}
    if split_cell_types_by_region:
        groups = [(region, 'label', tagged_colors, shown.loc[shown.region.eq(region)])
                  for region in ['CP', 'ACB']]
    else:
        groups = [('Hemisphere', 'hemisphere', HEMISPHERE_COLORS, shown),
                  ('Cell type', 'label', tagged_colors, shown),
                  ('Region', 'region', {'CP': '#c99419', 'ACB': '#334b62'}, shown)]
    # Center one bin on zero; identical bins cover the full cohort in every panel.
    half_bins = max(1, int(np.ceil(np.abs(shown[fields].to_numpy()).max() / bin_width)))
    edges = (np.arange(-half_bins, half_bins + 2) - .5) * bin_width
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(len(groups), 3, figsize=(14.5, 3.2 * len(groups) + .4), sharex=True, sharey='row',
                                 layout='constrained')
        for row, (heading, field, colors, cohort) in enumerate(groups):
            peak_count = 0
            for ax, (term, _) in zip(axes[row], TERMS):
                for group, color in colors.items():
                    values = cohort.loc[cohort[field].eq(group), f'{term}_t'].to_numpy()
                    if not len(values):
                        raise ValueError(f'No neurons in {field} group {group}')
                    counts, _ = np.histogram(values, bins=edges)
                    if counts.sum() != len(values):
                        raise ValueError('Histogram bins do not cover all neurons')
                    peak_count = max(peak_count, counts.max())
                    ax.stairs(counts, edges, fill=True, color=color, alpha=.16, linewidth=0)
                    ax.stairs(counts, edges, color=color, linewidth=1.7)
                ax.axvline(0, color='.6', lw=.8, ls='--', zorder=0)
                ax.set_xlim(edges[0], edges[-1])
                ax.grid(axis='y', alpha=.12)
                ax.set_axisbelow(True)
            axes[row, 0].set_ylabel(f'{heading}\nUnit count')
            axes[row, 0].set_ylim(0, peak_count * 1.08)
            axes[row, 0].yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            handles = [Line2D([], [], color=color, linewidth=2,
                              label=f'{heading + "-" if split_cell_types_by_region else ""}{group} '
                                    f'(n={cohort[field].eq(group).sum()})')
                       for group, color in colors.items()]
            axes[row, 0].legend(handles=handles, loc='upper left', frameon=False,
                                fontsize=11, handlelength=1.8)
        for column, (_, label) in enumerate(TERMS):
            axes[0, column].set_title(f'{label} t')
            axes[-1, column].set_xlabel('t-statistic (signed log)')
        axes[0, 0].set_xscale('symlog', linthresh=linear_threshold, linscale=.5)
        ticks = np.array([-30, -10, -3, -1, 0, 1, 3, 10, 30])
        axes[0, 0].set_xticks(ticks[(ticks >= edges[0]) & (ticks <= edges[-1])])
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{value:g}'))
        axes[0, 0].xaxis.set_minor_locator(NullLocator())
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)


def draw_magnitude_reliability(data, path, examples=None, linear_threshold=1., dpi=180):
    shown = data.loc[data.plotted]
    stable = shown.loc[shown.cv_complete]
    if shown.empty or stable.empty:
        raise ValueError('Magnitude and reliability require finite statistics and complete cross-validation')
    coefficient_fields = [f'{term}_{suffix}' for term, _ in TERMS for suffix in ['beta', 'fold_min', 'fold_max']]
    coefficient_limit = max(1.15 * np.abs(stable[coefficient_fields]).to_numpy().max(),
                            1.15 * np.abs(shown[[f'{term}_beta' for term, _ in TERMS]]).to_numpy().max(), 2.)
    t_limit = max(1.15 * np.abs(shown[[f'{term}_t' for term, _ in TERMS]]).to_numpy().max(), 2.)
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), layout='constrained')
        for column, (term, label) in enumerate(TERMS):
            ax = axes[0, column]
            scatter_types(ax, shown, f'{term}_beta', f'{term}_t')
            signed_log_axes(ax, coefficient_limit, t_limit, linear_threshold)
            ax.set(title=label, xlabel='Coefficient (Hz; signed log)', ylabel='t-statistic (signed log)')
            ax = axes[1, column]
            for group, color in COLORS.items():
                part = stable.loc[stable.label.eq(group)]
                ax.vlines(part[f'{term}_beta'], part[f'{term}_fold_min'],
                          part[f'{term}_fold_max'], color=color, alpha=.25, lw=.7)
            scatter_types(ax, stable, f'{term}_beta', f'{term}_fold_median')
            signed_log_axes(ax, coefficient_limit, coefficient_limit, linear_threshold)
            ax.plot([-coefficient_limit, coefficient_limit], [-coefficient_limit, coefficient_limit],
                    color='#555555', ls='--', lw=1, zorder=0)
            ax.set(xlabel='Full-data coefficient (Hz; signed log)',
                   ylabel='Fold median and range (Hz; signed log)')
            for row, y_field in [(0, f'{term}_t'), (1, f'{term}_fold_median')]:
                ax = axes[row, column]
                if examples is not None:
                    for example in examples.loc[examples.term.eq(term)].itertuples():
                        point = shown.loc[shown.global_unit_id.eq(example.global_unit_id)].iloc[0]
                        x, y = point[f'{term}_beta'], point[y_field]
                        ax.scatter([x], [y], s=60, facecolors='none', edgecolors='#222222', lw=.9, zorder=5)
                        offset = (-7, 7) if example.code == 'C1' and row == 1 else (5, 6)
                        ax.annotate(example.code, (x, y), xytext=offset, textcoords='offset points',
                                    ha='right' if offset[0] < 0 else 'left',
                                    fontsize=8, weight='bold', zorder=6,
                                    bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=.7))
        cell_type_legend(fig, shown)
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


def draw_diagnostics(data, output, examples=None):
    draw_t_statistics(data, output / 'interaction_contrasts.png')
    draw_magnitude_reliability(data, output / 'coefficient_reliability.png', examples=examples)
    shown = data.loc[data.status.eq('fit')]
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout='constrained')
        for ax, (term, label) in zip(axes, TERMS):
            scatter_types(ax, shown, f'{term}_beta', f'time_adjusted_{term}_beta')
            limits = np.array([ax.get_xlim(), ax.get_ylim()])
            lo, hi = limits.min(), limits.max()
            ax.plot([lo, hi], [lo, hi], color='.3', ls='--', lw=.8, zorder=0)
            ax.set(title=label, xlabel='Primary coefficient (Hz)',
                   ylabel='Time-adjusted coefficient (Hz)', xlim=(lo, hi), ylim=(lo, hi))
        axes[0].legend(frameon=False, fontsize=8)
        fig.savefig(output / 'time_trend_sensitivity.png', dpi=180)
        plt.close(fig)


def load_validated_results(source_results, unit_filters=None):
    """Check cached neuron eligibility, recording identities, and fitted statistics."""
    source = resolve(source_results)
    data = pd.read_csv(source / 'unit_contrasts.csv')
    folds = pd.read_csv(source / 'crossvalidation_folds.csv')
    support = pd.read_csv(source / 'session_support.csv').set_index('recording')
    fit_cfg = OmegaConf.load(source / 'config.yaml')
    resolved_filters = load_unit_filters(unit_filters)
    saved_filters = load_unit_filters(fit_cfg.unit_filters)
    if OmegaConf.to_container(resolved_filters) != OmegaConf.to_container(saved_filters):
        raise ValueError('Saved fit filters differ from the requested population filters')
    if data.empty or data.global_unit_id.duplicated().any() or set(data.recording) != set(support.index):
        raise ValueError('Expected one row per neuron and matching fitted session identities')
    for recording_id, local in data.groupby('recording'):
        with Recording(resolve(fit_cfg.recording_root) / f'{recording_id}.h5') as recording:
            if recording.identity != support.loc[recording_id, 'source_identity']:
                raise ValueError(f'Recording changed since fitting: {recording_id}')
            _, eligible = selected_units(recording, regions=list(fit_cfg.regions), unit_filters=resolved_filters)
            eligible = eligible.loc[eligible.label.isin(fit_cfg.labels)]
            if set(local.global_unit_id) != set(eligible.global_unit_id):
                raise ValueError(f'Cached neuron eligibility differs from current selection: {recording_id}')
    complete = data.loc[data.cv_complete].set_index('global_unit_id')
    valid_folds = folds.loc[folds.global_unit_id.isin(complete.index) & folds.status.eq('fit')]
    if valid_folds.duplicated(['global_unit_id', 'fold']).any():
        raise ValueError('Duplicate per-neuron cross-validation fits')
    grouped = valid_folds.groupby('global_unit_id')
    if not grouped.size().reindex(complete.index).eq(fit_cfg.validation.folds).all():
        raise ValueError('Incomplete cross-validation summaries')
    shown = data.loc[data.plotted]
    for term, _ in TERMS:
        np.testing.assert_allclose(shown[f'{term}_t'], shown[f'{term}_beta'] / shown[f'{term}_se'])
        for statistic in ['min', 'median', 'max']:
            actual = grouped[f'{term}_beta'].agg(statistic).reindex(complete.index)
            np.testing.assert_allclose(actual, complete[f'{term}_fold_{statistic}'])
    print(f'Verified {len(data)} neurons in {len(support)} recordings; '
          f'{len(shown)} finite t-statistics and {len(complete)} complete fold summaries.')
    return data, fit_cfg, resolved_filters


def run_summary(cfg):
    """Verify saved fits against current unit eligibility, then export the slide figures."""
    if not np.isfinite(cfg.signed_log_linear_threshold) or cfg.signed_log_linear_threshold <= 0 or cfg.dpi <= 0:
        raise ValueError('Signed-log threshold and figure resolution must be positive')
    data, fit_cfg, cfg.unit_filters = load_validated_results(cfg.source_results, cfg.get('unit_filters'))
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    draw_t_statistics(data, output / 't_statistics.png', cfg.signed_log_linear_threshold, cfg.dpi)
    draw_t_statistics(data, output / 't_statistics_error_reduction.png',
                      cfg.signed_log_linear_threshold, cfg.dpi, color_by_error_reduction=True)
    draw_error_reduction_distributions(data, output / 'error_reduction_distributions.png',
                                       bin_width_percent=cfg.error_reduction_bin_width_percent,
                                       dpi=cfg.dpi)
    draw_error_reduction_distributions(data, output / 'error_reduction_by_t.png',
                                       bin_width_percent=cfg.error_reduction_bin_width_percent,
                                       dpi=cfg.dpi, abs_t_thresholds=cfg.error_reduction_abs_t_thresholds)
    draw_magnitude_reliability(data, output / 'magnitude_reliability.png',
                               linear_threshold=cfg.signed_log_linear_threshold, dpi=cfg.dpi)
    draw_group_distributions(data, output / 'group_t_distributions.png',
                             bin_width=cfg.distribution_bin_width,
                             linear_threshold=cfg.signed_log_linear_threshold, dpi=cfg.dpi)
    draw_group_distributions(data, output / 'regional_cell_type_t_distributions.png',
                             bin_width=cfg.distribution_bin_width,
                             linear_threshold=cfg.signed_log_linear_threshold, dpi=cfg.dpi,
                             split_cell_types_by_region=True)
    cfg.recording_root = fit_cfg.recording_root
    for field in ['regions', 'labels', 'model', 'window', 'window_s', 'uncertainty', 'validation']:
        cfg[field] = fit_cfg[field]
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'Saved t_statistics.png, t_statistics_error_reduction.png, error_reduction_distributions.png, '
          f'error_reduction_by_t.png, magnitude_reliability.png, group_t_distributions.png, '
          f'and regional_cell_type_t_distributions.png in {output}')
