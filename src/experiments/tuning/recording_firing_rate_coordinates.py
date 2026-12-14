"""Add CCF position strips to the existing slope-ordered firing-rate heatmaps."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, FuncNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording


COORDINATES = [('ccf_ml', 'ML', 'Medial–lateral', 'viridis'),
               ('ccf_ap', 'AP', 'Anterior–posterior', 'cividis'),
               ('ccf_dv', 'DV', 'Dorsal–ventral', 'magma')]


def plot_panels(panels, norms, cfg, path):
    raw = cfg.get('rate_scale', 'zscore') == 'hz'
    pre_opto = cfg.get('pre_opto', False)
    session_scale = raw and cfg.get('session_rate_scale', False)
    log_colors = raw and cfg.get('rate_color_transform', 'linear') == 'log1p'
    show_coordinates = cfg.get('show_coordinates', True)
    drift_order = cfg.get('row_order') == 'drift_ptp'
    coordinates = COORDINATES if show_coordinates else []
    heatmap_column = len(coordinates)
    overview = len(panels) > 1
    rows, columns = (int(np.ceil(len(panels) / 2)), 2) if overview else (1, 1)
    fig = plt.figure(figsize=(18, 5 * rows) if overview and drift_order else
                     ((18, 14) if overview else (13, 9)))
    grid = fig.add_gridspec(rows, columns, left=.15 if drift_order else .065, right=.94 if session_scale else .88,
                           bottom=.17 if show_coordinates else (.09 if overview else .12),
                           top=(.83 if overview else .80) if drift_order else (.87 if overview else .80),
                           hspace=.50 if drift_order else .42,
                           wspace=.65 if drift_order else (.40 if session_scale else .23))
    max_minutes = np.ceil(max(p['edges'][-1] for p in panels) / 10) * 10
    for i, panel in enumerate(panels):
        widths = [.22] * len(coordinates) + ([8, .16, .25] if session_scale else [8])
        sub = grid[i // columns, i % columns].subgridspec(
            1, len(widths), width_ratios=widths, wspace=.06)
        n = len(panel['units'])
        for j, (field, short, _, cmap) in enumerate(coordinates):
            ax = fig.add_subplot(sub[0, j])
            colors = plt.get_cmap(cmap).copy()
            colors.set_bad('#bdbdbd')
            ax.imshow(panel['units'][field].to_numpy(float)[:, None] / 1000,
                      cmap=colors, norm=norms[field], aspect='auto', interpolation='nearest',
                      extent=[0, 1, n + .5, .5])
            ax.set_title(short, fontsize=9, pad=6)
            ax.set_xticks([])
            ax.set_yticks([1, n] if j == 0 else [])
            if j == 0:
                ax.set_ylabel('Neuron rank', fontsize=11)
            ax.tick_params(labelsize=9, length=2)
            for spine in ax.spines.values():
                spine.set_visible(False)
        ax = fig.add_subplot(sub[0, heatmap_column])
        if raw:
            limit = (float(np.nanpercentile(panel['rates'], cfg.rate_upper_percentile))
                     if session_scale else float(cfg.rate_max_hz))
            if cfg.get('session_rate_limits'):
                limit = float(cfg.session_rate_limits[panel['date']])
            limit = max(limit, float(cfg.get('rate_log_offset_hz', .1)))
            if log_colors:
                offset = float(cfg.rate_log_offset_hz)
                rate_norm = FuncNorm((lambda x: np.log1p(x / offset),
                                      lambda x: offset * np.expm1(x)), vmin=0, vmax=limit)
            else:
                rate_norm = Normalize(0, limit)
        else:
            rate_norm = Normalize(-cfg.zscore_limit, cfg.zscore_limit)
        im = ax.pcolormesh(panel['edges'], np.arange(n + 1) + .5, panel['rates'],
                           cmap='viridis' if raw else 'RdBu_r',
                           norm=rate_norm,
                           shading='flat', rasterized=True)
        if session_scale:
            bar = fig.colorbar(im, cax=fig.add_subplot(sub[0, heatmap_column + 2]), extend='max')
            ticks = [value for value in [0, .1, 1, 10] if value < limit * .8] + [limit]
            bar.set_ticks(ticks, labels=[f'{value:.3g}' for value in ticks])
            bar.set_label('Firing rate (Hz)', fontsize=10)
            bar.ax.tick_params(labelsize=9)
        panel_minutes = panel['edges'][-1] if drift_order else max_minutes
        ax.set(xlim=(0, panel_minutes), ylim=(n + .5, .5), yticks=[],
               xlabel='' if drift_order else 'Recording time (min)',
               xticks=np.arange(0, panel_minutes + 1e-8, 20))
        title = f'{panel["date"]} · {n} neurons'
        if drift_order:
            valid_count = int(np.isfinite(panel['units'].drift_ptp.to_numpy(float)).sum())
            title = panel['date']
            for count, center, status in [(valid_count, 1 - valid_count / (2 * n), 'available'),
                                          (n - valid_count, (n - valid_count) / (2 * n), 'missing')]:
                if count:
                    ax.text(-.04, center, f'Drift_PTP {status}\n(n = {count})', transform=ax.transAxes,
                            ha='right', va='center', fontsize=10)
            if 0 < valid_count < n:
                ax.hlines(valid_count + .5, panel['edges'][0], panel['edges'][-1],
                          color='#e31a1c', ls='-', lw=2)
        ax.set_title(title, fontsize=13 if drift_order else 14, pad=13)
        if not show_coordinates:
            ax.set_yticks([1, n])
            ax.set_ylabel('' if drift_order else 'Neuron rank', fontsize=11)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        if np.isfinite(panel['opto']) and 0 < panel['opto'] < panel['edges'][-1]:
            ax.axvline(panel['opto'], color='#333333', ls='--', lw=1)
    if not session_scale:
        bar = fig.colorbar(im, cax=fig.add_axes([.91, .30, .014, .45]))
        bar.set_label('Firing rate (Hz)' if raw else 'Firing rate · Within-neuron z-score', fontsize=12)
    for j, (field, short, label, cmap) in enumerate(coordinates):
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norms[field], cmap=cmap),
                           cax=fig.add_axes([.10 + j * .28, .065, .21, .014]),
                           orientation='horizontal')
        bar.set_label(f'{short} · {label} · CCF (mm)', fontsize=11)
        bar.ax.tick_params(labelsize=9)
    order_label = 'Same neuron order as previous figure' if pre_opto else 'Rows ordered from increasing to decreasing trends'
    if drift_order:
        order_label = 'Highest → lowest drift PTP'
    time_label = (f'{cfg.fine_bin_seconds * 1000:g} ms bins · {cfg.smoothing_minutes:g}-minute moving average'
                  if cfg.get('smoothing_minutes') else f'{cfg.bin_minutes:g}-minute bins')
    if drift_order:
        fig.supylabel('Neurons', x=.02, y=.46, fontsize=13)
        fig.supxlabel('Time (minutes)', x=.5, y=.025, fontsize=13)
        heading = 'Firing rates ordered by drift_PTP'
        if cfg.get('comparison_label'):
            heading += ' · ' + cfg.comparison_label
        if cfg.get('qc') == 'default':
            sorting_label = ' + '.join(str(label).upper() for label in cfg.sorting)
            heading = 'Firing rate across recording'
            time_label += f' · default_qc = True · {sorting_label}'
        fig.suptitle(heading, fontsize=19, y=.97)
        fig.text(.5, .92, time_label, ha='center', fontsize=13)
    else:
        fig.suptitle('Firing-rate trends and CCF position\n'
                     f'{time_label} · {order_label}', fontsize=19, y=.97)
    scale_text = (f'Log colors · Separate session scales · Top {100 - cfg.rate_upper_percentile:g}% saturated'
                  if log_colors and session_scale else 'Linear Hz scale · Shared coordinate scales')
    if not drift_order:
        fig.text(.5, .905 if overview else .865,
                 ('Before optotagging only · ' + scale_text if pre_opto else
                  'Shared coordinate scales across sessions · Dashed line: optotagging starts'),
                 ha='center', fontsize=11)
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(path.resolve(), flush=True)


def run(cfg):
    cached = Path(cfg.firing_rate_results)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    coverage = pd.read_csv(cached / 'recording_coverage.csv')
    panels, inventory = [], []
    fields = [c[0] for c in COORDINATES]
    for entry in coverage.itertuples():
        if entry.status != 'row_zscore':
            continue
        with Recording(entry.source) as recording:
            units = recording.units
            units = units.loc[units.decoder_label.isin(list(cfg.sorting))].copy()
            for field in fields:
                if field not in units:
                    units[field] = np.nan
            valid = np.isfinite(units[fields].to_numpy(float)).all(1)
        inventory.append(dict(recording_id=entry.recording_id, units=len(units),
                              units_with_coordinates=int(valid.sum())))
        if not valid.any():
            continue
        table = pd.read_csv(cached / entry.recording_id / 'neuron_bin_firing_rates.csv')
        matrix = table.pivot(index='plot_row', columns='bin_start_min',
                             values='firing_rate_row_zscore').sort_index()
        identity = table.drop_duplicates('plot_row').sort_values('plot_row')
        np.testing.assert_array_equal(identity.plot_row, np.arange(1, len(units) + 1))
        if set(identity.id) != set(units.id):
            raise ValueError(f'Cached unit selection differs for {entry.recording_id}')
        ordered = identity[['plot_row', 'id', 'displayed_rate_slope_per_min']].merge(
            units[['id', *fields]], on='id', how='left', validate='one_to_one', sort=False)
        np.testing.assert_array_equal(ordered.id, identity.id)
        bins = table.drop_duplicates('bin_start_min').sort_values('bin_start_min')
        widths = bins.bin_end_min.to_numpy() - bins.bin_start_min.to_numpy()
        np.testing.assert_allclose(widths[:-1], cfg.bin_minutes)
        if not 0 < widths[-1] <= cfg.bin_minutes + 1e-8:
            raise ValueError('Invalid final bin duration')
        np.testing.assert_allclose(np.nanmean(matrix.to_numpy(), axis=1), 0, atol=1e-9)
        if (np.diff(ordered.displayed_rate_slope_per_min) > 1e-12).any():
            raise ValueError('Cached slope order is inconsistent')
        ordered.to_csv(output / f'{entry.recording_id}_row_coordinates.csv', index=False)
        panels.append(dict(date=entry.session[:10], recording_id=entry.recording_id,
                           units=ordered, rates=matrix.to_numpy(),
                           edges=np.r_[bins.bin_start_min, bins.bin_end_min.iloc[-1]],
                           opto=entry.optotagging_start_min))
    if not panels:
        raise ValueError('No recordings have CCF coordinates and cached firing-rate heatmaps')
    norms = {}
    for field in fields:
        values = np.concatenate([p['units'][field].to_numpy(float) / 1000 for p in panels])
        norms[field] = Normalize(np.floor(np.nanmin(values) * 10) / 10,
                                 np.ceil(np.nanmax(values) * 10) / 10)
    pd.DataFrame(inventory).to_csv(output / 'coordinate_coverage.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_panels(panels, norms, cfg, output / 'ccf_sessions_firing_rate_overview.png')
    for panel in panels:
        plot_panels([panel], norms, cfg, output / f'{panel["recording_id"]}_ccf_firing_rates.png')
    print(f'{len(panels)} recordings; {sum(len(p["units"]) for p in panels)} neurons.', flush=True)
