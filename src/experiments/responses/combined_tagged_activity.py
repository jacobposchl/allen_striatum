"""Combine cell-type-ordered cue PSTHs and drift-ordered session activity."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, to_rgba
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.pooled_go_cue_psth import CONDITIONS


def load_sources(cfg):
    cue_root, session_root = resolve(cfg.cue_source), resolve(cfg.session_source)
    cue_cfg = OmegaConf.load(cue_root / 'config.yaml')
    session_cfg = OmegaConf.load(session_root / 'config.yaml')
    filters = load_unit_filters(cfg.get('unit_filters'))
    for original in (cue_cfg, session_cfg):
        if load_unit_filters(original.unit_filters) != filters:
            raise ValueError('Saved unit filters differ from the requested filters')
    for key in ('recording_root', 'regions', 'labels'):
        if cue_cfg[key] != session_cfg[key]:
            raise ValueError(f'The two source analyses differ in {key}')
    if (cue_cfg.row_order != 'ccf_dv_ascending'
            or session_cfg.row_order.column != 'drift_ptp'
            or session_cfg.row_order.ascending):
        raise ValueError('Expected the original anatomical and descending-drift row orders')

    cue_units = pd.read_csv(cue_root / 'units.csv', float_precision='round_trip').sort_values('plot_row').reset_index(drop=True)
    session_units = pd.read_csv(session_root / 'tagged_units.csv', float_precision='round_trip').sort_values('plot_row').reset_index(drop=True)
    for units in (cue_units, session_units):
        if units.empty or units.global_unit_id.duplicated().any():
            raise ValueError('Each source must contain unique units')
        np.testing.assert_array_equal(units.plot_row, np.arange(len(units)) + 1)
    if set(cue_units.global_unit_id) != set(session_units.global_unit_id):
        raise ValueError('The heatmaps contain different unit cohorts')
    if not cue_units.ccf_dv.is_monotonic_increasing or not session_units.drift_ptp.is_monotonic_decreasing:
        raise ValueError('Saved rows do not follow their declared order')

    audits = pd.read_csv(session_root / 'selection_audit.csv').set_index('recording')
    current_parts = []
    for path in sorted(resolve(cue_cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, regions=cue_cfg.regions, unit_filters=filters)
            units = units.loc[units.label.isin(cue_cfg.labels)]
            if units.empty:
                continue
            if path.stem not in audits.index or recording.identity != audits.loc[path.stem, 'source_identity']:
                raise ValueError(f'Source recording changed: {path.name}; regenerate the source analyses')
            current_parts.append(units)
    if not current_parts:
        raise ValueError('No eligible source units')
    current = pd.concat(current_parts).set_index('global_unit_id')
    if not current.index.is_unique or set(current.index) != set(cue_units.global_unit_id):
        raise ValueError('Saved cohort no longer matches shared unit eligibility')
    for saved in (cue_units, session_units):
        actual = current.loc[saved.global_unit_id]
        for field in ('label', 'decoder_label', 'drift_ptp'):
            np.testing.assert_array_equal(saved[field].to_numpy(), actual[field].to_numpy())
    for field in ('ccf_dv', 'ccf_ml', 'ccf_acronym'):
        np.testing.assert_array_equal(cue_units[field].to_numpy(), current.loc[cue_units.global_unit_id, field].to_numpy())

    table = pd.read_csv(cue_root / 'condition_psth_hz.csv', float_precision='round_trip')
    rate_columns = [column for column in table if column.endswith('s_hz')]
    centers = np.array([float(column[:-4]) for column in rate_columns])
    edges = np.linspace(*cue_cfg.window_s, len(centers) + 1)
    np.testing.assert_allclose(centers, (edges[:-1] + edges[1:]) / 2, atol=1e-10)
    np.testing.assert_allclose(np.diff(edges), cue_cfg.bin_size_s, atol=1e-10)
    if table.duplicated(['global_unit_id', 'outcome', 'choice_side']).any() or len(table) != 4 * len(cue_units):
        raise ValueError('Expected exactly one row per unit and cue condition')
    rates = []
    for outcome, side in CONDITIONS:
        part = table.loc[table.outcome.eq(outcome) & table.choice_side.eq(side)].set_index('global_unit_id')
        part = part.loc[cue_units.global_unit_id]
        np.testing.assert_array_equal(part.plot_row, cue_units.plot_row)
        rates.append(part[rate_columns].to_numpy(float))
    rates = np.stack(rates)
    limits = np.asarray(cue_cfg.resolved_color_limits_hz, float)
    np.testing.assert_allclose(limits, np.nanpercentile(rates, list(cue_cfg.color_percentiles)))

    display_columns = int(session_cfg.figure.width * session_cfg.figure.dpi)
    session_rates = np.full((len(session_units), display_columns), np.nan)
    maximum = 0.
    with np.load(session_root / 'tagged_firing_rates.npz', allow_pickle=False) as arrays:
        for key, units in session_units.groupby('array_key', sort=False):
            full_rates = arrays[key + '_firing_rate_hz']
            bin_edges = arrays[key + '_bin_edges_s']
            if full_rates.shape != (len(units), len(bin_edges) - 1):
                raise ValueError(f'Unexpected array shape: {key}')
            np.testing.assert_array_equal(np.sort(units.array_row), np.arange(len(units)))
            if np.any(full_rates < 0) or not np.all(np.diff(bin_edges) > 0):
                raise ValueError(f'Invalid session rates or bin edges: {key}')
            duration = bin_edges[-1] - bin_edges[0]
            times = (np.arange(display_columns) + .5) / display_columns * duration
            columns = np.searchsorted(bin_edges - bin_edges[0], times, side='right') - 1
            session_rates[units.index] = full_rates[units.array_row.to_numpy()[:, None], columns]
            maximum = max(maximum, float(np.nanmax(full_rates)))
    return cue_units, session_units, rates, edges, limits, session_rates, maximum, cue_cfg, session_cfg, filters


def draw(cue_units, session_units, rates, edges, limits, session_rates, maximum, cfg, session_cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig = plt.figure(figsize=(cfg.figure.width, cfg.figure.height))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], left=.07, right=.94,
                            bottom=.09, top=.93, wspace=.22)
    left = outer[0, 0].subgridspec(2, 4, width_ratios=[.024, 1, 1, .045], hspace=.065, wspace=.13)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#cfcfcf')
    type_colors = cfg.cell_type_colors
    strip_colors = np.array([to_rgba(type_colors[label]) for label in cue_units.label])[:, None]
    group_sizes = cue_units.label.value_counts().reindex(list(cfg.cell_type_order)).to_numpy()
    group_starts = np.r_[0, np.cumsum(group_sizes)[:-1]]
    group_centers = group_starts + (group_sizes + 1) / 2
    boundaries = np.cumsum(group_sizes)[:-1] + .5
    cue_axes = []
    for row, outcome_label in enumerate(['Reward', 'Omission + ignore']):
        strip = fig.add_subplot(left[row, 0])
        strip.imshow(strip_colors, origin='upper', aspect='auto', interpolation='nearest',
                     extent=[0, 1, len(cue_units) + .5, .5])
        strip.set(xticks=[], yticks=group_centers, yticklabels=list(cfg.cell_type_order),
                  ylabel=outcome_label)
        strip.tick_params(axis='y', length=0, pad=6, labelsize=9)
        for label in strip.get_yticklabels():
            label.set_color(type_colors[label.get_text()])
        for spine in strip.spines.values():
            spine.set_visible(False)
    for index, (outcome, side) in enumerate(CONDITIONS):
        row, col = divmod(index, 2)
        ax = fig.add_subplot(left[row, col + 1])
        cue_axes.append(ax)
        image = ax.imshow(np.ma.masked_invalid(rates[index]), origin='upper', aspect='auto',
                          interpolation='nearest', extent=[edges[0], edges[-1], len(cue_units) + .5, .5],
                          cmap=cmap, norm=Normalize(*limits))
        ax.axvline(0, color='white', ls='--', lw=.8)
        for boundary in boundaries:
            ax.axhline(boundary, color='white', lw=.8)
        ax.set(yticks=[], xticks=np.arange(edges[0], edges[-1] + .5))
        ax.tick_params(axis='x', labelbottom=row == 1, labelsize=9, length=3)
        if row == 0:
            ax.set_title(side.capitalize(), fontsize=13, pad=8)
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
    cue_center = (cue_axes[0].get_position().x0 + cue_axes[1].get_position().x1) / 2
    fig.text(cue_center, .035, 'time (s) around cue', ha='center', va='center', fontsize=11)
    finite = rates[np.isfinite(rates)]
    below, above = (finite < limits[0]).any(), (finite > limits[1]).any()
    extend = 'both' if below and above else 'min' if below else 'max' if above else 'neither'
    cue_bar = fig.colorbar(image, cax=fig.add_subplot(left[:, 3]), extend=extend)
    cue_bar.set_label('Firing rate (Hz)', fontsize=10)
    cue_bar.ax.tick_params(labelsize=9)
    cue_bar.outline.set_linewidth(.5)

    right = outer[0, 1].subgridspec(1, 3, width_ratios=[.018, 1, .025], wspace=.035)
    strip, ax, color_ax = [fig.add_subplot(right[0, col]) for col in range(3)]
    drift = session_units.drift_ptp.to_numpy()
    row_edges = (np.r_[drift[0] + (drift[0] - drift[1]) / 2,
                       (drift[:-1] + drift[1:]) / 2,
                       drift[-1] + (drift[-1] - drift[-2]) / 2]
                 if len(drift) > 1 else np.array([drift[0] + .5, drift[0] - .5]))
    norm = LogNorm(vmin=session_cfg.figure.log_rate_floor_hz, vmax=maximum, clip=True)
    mesh = ax.pcolormesh(np.linspace(0, 100, session_rates.shape[1] + 1), row_edges,
                         np.ma.masked_invalid(session_rates), cmap=cmap, norm=norm, shading='flat')
    for row, label in enumerate(session_units.label):
        strip.add_patch(Rectangle((0, row_edges[row]), 1, row_edges[row + 1] - row_edges[row],
                                  facecolor=type_colors[label], linewidth=0))
    ylimits = (row_edges.min(), np.ceil(row_edges.max() / 5) * 5)
    ax.set(xlim=(0, 100), ylim=ylimits, yticks=[], xticks=[0, 25, 50, 75, 100],
           xlabel='Recording time (%)')
    strip.set(xlim=(0, 1), ylim=ylimits, xticks=[], ylabel='Drift')
    strip.yaxis.set_major_locator(MultipleLocator(5))
    strip.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    strip.tick_params(axis='y', length=3, pad=5, labelsize=9)
    for axis in (strip, ax):
        for spine in axis.spines.values():
            spine.set_visible(False)
    ticks = [norm.vmin] + [value for exponent in range(-4, 5) for factor in (1, 3)
                          if norm.vmin < (value := factor * 10. ** exponent) <= norm.vmax]
    bar = fig.colorbar(mesh, cax=color_ax,
                      label='Rate (log Hz, 50ms bin, 1-min sliding mean)', ticks=ticks)
    bar.set_ticklabels([f'≤{ticks[0]:g}'] + [f'{value:g}' for value in ticks[1:]])
    bar.ax.tick_params(labelsize=9)
    bar.outline.set_linewidth(.5)
    right_x = strip.get_position().x0
    fig.legend(handles=[Patch(facecolor=type_colors[label], label=label) for label in cfg.cell_type_order],
               loc='upper center', bbox_to_anchor=((right_x + .94) / 2, .995), ncol=2,
               frameon=False, fontsize=10, handlelength=1.5, columnspacing=1.5)
    fig.canvas.draw()
    for text in fig.findobj(match=Text):
        text.set_fontsize(text.get_fontsize() * float(cfg.figure.font_scale))
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    cue_units, session_units, rates, edges, limits, session_rates, maximum, cue_cfg, session_cfg, filters = load_sources(cfg)
    type_rank = {label: index for index, label in enumerate(cfg.cell_type_order)}
    if set(cue_units.label) != set(type_rank) or set(cfg.cell_type_colors) != set(type_rank):
        raise ValueError('Every plotted cell type must have an explicit order and color')
    order = cue_units.assign(cell_type_order=cue_units.label.map(type_rank)).sort_values(
        ['cell_type_order', 'ccf_dv', 'global_unit_id'], kind='stable').index.to_numpy()
    np.testing.assert_array_equal(np.sort(order), np.arange(len(cue_units)))
    cue_units = cue_units.iloc[order].reset_index(drop=True)
    cue_units = cue_units.rename(columns={'plot_row': 'source_plot_row'})
    cue_units['plot_row'] = np.arange(len(cue_units)) + 1
    rates = rates[:, order, :]
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'combined_tagged_activity.png'
    draw(cue_units, session_units, rates, edges, limits, session_rates, maximum, cfg, session_cfg, path)
    cue_units.to_csv(output / 'cue_unit_order.csv', index=False)
    saved = OmegaConf.merge(cfg, {'unit_filters': filters, 'cue_analysis': cue_cfg,
                                 'session_analysis': session_cfg, 'unit_count': len(cue_units),
                                 'cue_display_order': ['cell_type_order', 'ccf_dv', 'global_unit_id'],
                                 'source_identities_verified': True,
                                 'current_shared_filter_cohort_verified': True,
                                 'session_color_limits_hz': [session_cfg.figure.log_rate_floor_hz, maximum]})
    OmegaConf.save(saved, output / 'config.yaml')
    print(f'Verified {len(cue_units)} matching units; all four cue panels share D1/D2 order, with depth order within each type.')
    print(f'Saved {path}')
