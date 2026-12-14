"""Behavior-domain rate trajectories and first/last-ten-minute comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.plotting import STYLE, COLORS
from src.data.recording import Recording
from src.data.task import recording_path


def run(source, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    source, output = Path(source), Path(output)
    cfg = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(source / 'units.csv')
    bin_size_s = 10.
    smoothing_bins = 3
    with Recording(recording_path(cfg)) as recording:
        source_units = recording.units.iloc[units.source_unit_row.to_numpy(int)]
        if not np.array_equal(source_units.global_unit_id, units.global_unit_id):
            raise ValueError('Saved units do not match recording rows')
        domain = recording.intervals('behavior')
        if len(domain) != 1 or domain[0, 1] - domain[0, 0] < 1200:
            raise ValueError('This comparison requires one continuous behavior domain of at least 20 minutes')
        start, stop = domain[0]
        origin = float(recording.info['origin_s'])
        edges = np.r_[np.arange(start, stop, bin_size_s), stop]
        windows = np.array([[start, start + 600], [stop - 600, stop]])
        speed_times, speed_values = recording.signal('speed', domain='behavior')
        speed_values = np.abs(np.asarray(speed_values, float).reshape(-1))
        valid_speed = np.isfinite(speed_times) & np.isfinite(speed_values) & (speed_times >= start) & (speed_times < stop)
        speed_samples = np.histogram(speed_times[valid_speed], bins=edges)[0]
        speed_sums = np.histogram(speed_times[valid_speed], bins=edges, weights=speed_values[valid_speed])[0]
        time_counts = np.empty((len(units), len(edges) - 1), dtype=np.int64)
        window_counts = np.empty((len(units), 2), dtype=np.int64)
        for i, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row))
            time_counts[i] = np.diff(np.searchsorted(spikes, edges, side='left'))
            window_counts[i] = np.diff(np.searchsorted(spikes, windows, side='left'), axis=1).ravel()
            assert time_counts[i].sum() == len(recording.spikes(int(row), start, stop))
    widths = np.diff(edges)
    rates = time_counts / widths
    mean = time_counts.sum(axis=1) / (stop - start)
    # Pool counts and exposure, truncating the centered window at domain edges.
    kernel = np.ones(smoothing_bins)
    smoothed_counts = np.array([np.convolve(row, kernel, mode='same') for row in time_counts])
    smoothed_exposure = np.convolve(widths, kernel, mode='same')
    speed_total = np.convolve(speed_sums, kernel, mode='same')
    speed_support = np.convolve(speed_samples, kernel, mode='same')
    smoothed_speed = np.divide(speed_total, speed_support, out=np.full_like(speed_total, np.nan), where=speed_support > 0)
    # Do not draw a continuous trace across bins without speed measurements.
    smoothed_speed[speed_samples == 0] = np.nan
    smoothed_rates = smoothed_counts / smoothed_exposure
    relative = np.divide(smoothed_rates, mean[:, None], out=np.full_like(smoothed_rates, np.nan),
                         where=mean[:, None] > 0)
    np.testing.assert_allclose((rates * widths).sum(axis=1), time_counts.sum(axis=1))
    units['early_hz'], units['late_hz'] = (window_counts / 600).T
    units['session_mean_hz'] = mean
    units['tag'] = units.label.where(units.label.isin(['D1', 'D2']), 'Unlabeled')
    output.mkdir(parents=True, exist_ok=True)
    columns = ['global_unit_id', 'id', 'ccf_acronym', 'decoder_label', 'depth', 'tag', 'early_hz', 'late_hz', 'session_mean_hz']
    table = units[columns].copy()
    np.savez_compressed(output / 'rate_timecourse.npz',
        global_unit_id=units.global_unit_id.to_numpy(str),
        edges_recording_s=edges - origin, counts=time_counts, rate_hz=rates,
        smoothed_rate_hz=smoothed_rates, relative_rate=relative,
        bin_size_s=bin_size_s, smoothing_bins=smoothing_bins)
    table.to_csv(output / 'neuron_rates.csv', index=False)
    pd.DataFrame(dict(start_recording_s=edges[:-1]-origin, stop_recording_s=edges[1:]-origin,
        native_samples=speed_samples, smoothed_speed_cm_s=smoothed_speed)).to_csv(output / 'running_speed.csv', index=False)
    pd.DataFrame(dict(window=['early', 'late'], start_source_s=windows[:, 0], stop_source_s=windows[:, 1],
        start_recording_min=(windows[:, 0] - origin) / 60,
        stop_recording_min=(windows[:, 1] - origin) / 60, duration_s=[600, 600])).to_csv(output / 'comparison_windows.csv', index=False)

    tag_colors = {name: COLORS[name] for name in ['D1', 'D2', 'Unlabeled']}
    region_colors = {'CP': '#9467BD', 'ACB': '#8C564B'}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12, 9.5))
        outer = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], left=.11, right=.96,
                                top=.86, bottom=.17, hspace=.37, wspace=.35)
        left = outer[:, 0].subgridspec(2, 3, height_ratios=[1, 6],
            width_ratios=[.018, .035, 1], wspace=.055, hspace=.2)
        region_ax, tag_ax, heat_ax = [fig.add_subplot(left[1, i]) for i in range(3)]
        speed_ax = fig.add_subplot(left[0, 2], sharex=heat_ax)
        speed_centers = ((edges[:-1] + edges[1:]) / 2 - origin) / 60
        speed_ax.plot(speed_centers, smoothed_speed, color='#475569', lw=1.1)
        speed_ax.fill_between(speed_centers, 0, smoothed_speed, color='#475569', alpha=.12)
        speed_ax.set(ylabel='cm/s', ylim=(0, None), title='Running speed · 30-s moving average')
        speed_ax.tick_params(axis='x', labelbottom=False)
        speed_ax.grid(axis='y', alpha=.15)
        region_ax.imshow(units.ccf_acronym.map({'CP': 0, 'ACB': 1}).to_numpy()[:, None],
            aspect='auto', interpolation='nearest', cmap=ListedColormap(list(region_colors.values())), vmin=0, vmax=1)
        region_ax.set(xticks=[], yticks=[np.flatnonzero(units.ccf_acronym.eq(r)).mean() for r in ['CP', 'ACB']],
                      yticklabels=[f'{r} · {units.ccf_acronym.eq(r).sum()}' for r in ['CP', 'ACB']])
        region_ax.tick_params(axis='y', length=0, pad=8)
        tag_ax.imshow(units.tag.map({'D1': 0, 'D2': 1, 'Unlabeled': 2}).to_numpy()[:, None],
            aspect='auto', interpolation='nearest', cmap=ListedColormap(list(tag_colors.values())), vmin=0, vmax=2)
        tag_ax.set(xticks=[], yticks=[], title='Tag')
        for ax in [region_ax, tag_ax]:
            for spine in ax.spines.values(): spine.set_visible(False)
        cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#9ca3af')
        time_edges = (edges - origin) / 60
        heat = heat_ax.pcolormesh(time_edges, np.arange(len(units) + 1), relative,
            cmap=cmap, vmin=0, vmax=2, shading='flat')
        heat_ax.set(ylim=(len(units), 0), yticks=[], xlabel='Recording time (min)',
                    title='Firing rate / neuron’s behavior-session mean')
        heat_ax.set_xticks(np.arange(0, 80, 10))
        heat_ax.set_xlim(time_edges[0], time_edges[-1])
        heat_ax.set_title('Firing rate / neuron’s behavior-session mean', pad=7, fontsize=10)
        heat_ax.axhline(units.ccf_acronym.eq('CP').sum(), color='#64748b', lw=.8)
        box = heat_ax.get_position()
        cax = fig.add_axes([box.x0, .105, box.width, .017])
        fig.colorbar(heat, cax=cax, orientation='horizontal', extend='max',
            ticks=[0, .5, 1, 1.5, 2], label='Relative rate · white = 1 · red saturates at ≥2')
        limit = max(float(units[['early_hz', 'late_hz']].max().max()) * 1.06, 1.)
        for ax, region in zip([fig.add_subplot(outer[0, 1]), fig.add_subplot(outer[1, 1])], ['CP', 'ACB']):
            subset = units.loc[units.ccf_acronym.eq(region)]
            region_limit = 25. if region == 'CP' else limit
            ax.plot([0, region_limit], [0, region_limit], '--', color='#64748b', lw=1, zorder=0)
            for tag in ['Unlabeled', 'D1', 'D2']:
                selected = subset.loc[subset.tag.eq(tag)]
                ax.scatter(selected.early_hz, selected.late_hz, color=tag_colors[tag],
                    s=24, alpha=.8, edgecolors='#64748b' if tag == 'Unlabeled' else 'white', linewidths=.35)
            ax.set(xlim=(0, region_limit) if region == 'CP' else (-.02 * limit, limit),
                   ylim=(0, region_limit) if region == 'CP' else (-.02 * limit, limit),
                   xlabel='First 10 min · firing rate (Hz)', ylabel='Last 10 min · firing rate (Hz)',
                   title=f'{region} · {len(subset)} units')
            ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.12)
        handles = [Line2D([], [], marker='o', ls='', color=tag_colors[t], label=t, markersize=6) for t in tag_colors]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.77, .935), ncol=3, frameon=False)
        fig.suptitle(f'{cfg.animal} · {str(cfg.session).split("_")[0]} · observed firing across behavior', fontsize=15, y=.985)
        fig.text(.11, .943, f'{len(units)} SUA/MUA units · 10-s bins · 30-s centered moving average · ordered by region and depth', fontsize=10)
        fig.text(.11, .025,
            f'Behavior domain: {(start-origin)/60:.2f}–{(stop-origin)/60:.2f} min. Scatter windows: '
            f'{(windows[0,0]-origin)/60:.2f}–{(windows[0,1]-origin)/60:.2f} and '
            f'{(windows[1,0]-origin)/60:.2f}–{(windows[1,1]-origin)/60:.2f} min.\n'
            'Counts include all behavior-domain spikes; no GLM trial exclusions. Dashed line: unchanged firing. Gray heatmap rows: silent.',
            fontsize=9, color='#526071')
        target = output / 'behavior_rate_comparison.png'
        fig.savefig(target, dpi=200)
        plt.close(fig)
    print(f'Saved {target}')
    print(table.groupby('ccf_acronym')[['early_hz', 'late_hz']].median().to_string())
    return target
