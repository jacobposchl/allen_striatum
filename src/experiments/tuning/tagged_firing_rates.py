"""Plot tagged units in global drift order using each session's relative time."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters


def collect_rates(cfg):
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError(f'No recordings found in {cfg.recording_root}')
    panels, audits = [], []
    width = float(cfg.bin_ms) / 1000
    window = float(cfg.window_minutes) * 60
    if not np.isfinite([width, window]).all() or min(width, window) <= 0:
        raise ValueError('Bin and window durations must be positive and finite')
    for path in paths:
        with Recording(path) as recording:
            all_units, eligible = selected_units(
                recording, regions=list(cfg.regions), unit_filters=cfg.unit_filters)
            units = eligible.loc[eligible.label.isin(cfg.labels)].copy()
            audits.append(dict(recording=path.stem, source_identity=recording.identity,
                               source_units=len(all_units),
                               quality_eligible=int(all_units.passes_unit_filters.sum()),
                               anatomy_eligible=len(eligible), tagged_units=len(units)))
            if units.empty:
                continue
            requested = recording.intervals(cfg.domain)
            if not len(requested):
                raise ValueError(f'No {cfg.domain} interval in {path.name}')
            start, end = requested[0, 0], requested[-1, 1]
            domain = intersect(requested, recording._interval('spikes/domain'))
            edges = np.r_[np.arange(0, end-start, width), end-start] + start
            cumulative_exposure = sum(np.clip(edges-a, 0, b-a) for a, b in domain)
            exposure = np.diff(cumulative_exposure)
            if not (exposure > 0).any():
                raise ValueError(f'No recorded exposure in {path.name}')
            counts = np.zeros((len(units), len(exposure)), dtype=np.int64)
            for row, source_row in enumerate(units.source_unit_row):
                spikes = recording.spikes(int(source_row), start=start, end=end)
                for a, b in domain:
                    low, high = np.searchsorted(spikes, [a, b], side='left')
                    counts[row] += np.histogram(spikes[low:high], bins=edges)[0]
            np.testing.assert_array_equal(
                counts.sum(1), recording.spike_counts(domain)[units.source_unit_row.to_numpy(int)])
            np.testing.assert_allclose(exposure.sum(), np.diff(domain, axis=1).sum())
            centers = (edges[:-1] + edges[1:]) / 2
            left = np.maximum(centers-window/2, start)
            right = np.minimum(centers+window/2, end)
            window_exposure = (np.interp(right, edges, cumulative_exposure)
                               - np.interp(left, edges, cumulative_exposure))
            rates = np.full(counts.shape, np.nan)
            for row in range(len(units)):
                cumulative_counts = np.r_[0, np.cumsum(counts[row])]
                window_counts = (np.interp(right, edges, cumulative_counts)
                                 - np.interp(left, edges, cumulative_counts))
                rates[row] = np.divide(window_counts, window_exposure,
                                       out=np.full(len(centers), np.nan), where=window_exposure > 0)
            # Independently check fractional boundary-bin weights at edges and the midpoint.
            for column in np.unique([0, len(centers)//2, len(centers)-1]):
                overlap = np.maximum(0, np.minimum(edges[1:], right[column])
                                     - np.maximum(edges[:-1], left[column]))
                weights = overlap / np.diff(edges)
                expected = (counts[[0, -1]] @ weights) / (exposure @ weights)
                np.testing.assert_allclose(rates[[0, -1], column], expected, atol=1e-8)
            units = units[['global_unit_id', 'source_unit_row', 'animal', 'session',
                           'ccf_acronym', 'label', 'decoder_label', 'drift_ptp']].rename(columns={'ccf_acronym': 'region'})
            units['drift_ptp'] = pd.to_numeric(units.drift_ptp, errors='raise')
            units['recording'] = path.stem
            units['group'] = units.region + '-' + units.label
            units['mean_rate_hz'] = counts.sum(1) / exposure.sum()
            units = units.reset_index(drop=True)
            panels.append(dict(units=units, rates=rates, counts=counts, exposure=exposure,
                               window_exposure=window_exposure, edges=edges, duration=end-start))
            print(f'{path.stem}: {len(units)} tagged units, {(end-start)/60:.2f} minutes', flush=True)
    panels.sort(key=lambda panel: (str(panel['units'].session.iloc[0]), panel['units'].recording.iloc[0]))
    if not panels:
        raise ValueError('No tagged units pass the requested filters')
    return panels, pd.DataFrame(audits)


def draw_heatmap(panels, units, cfg, path):
    total = len(units)
    norm = LogNorm(vmin=cfg.figure.log_rate_floor_hz,
                   vmax=max(np.nanmax(panel['rates']) for panel in panels), clip=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    fig = plt.figure(figsize=(cfg.figure.width, cfg.figure.height))
    grid = fig.add_gridspec(1, 3, width_ratios=[.018, 1, .025], wspace=.035,
                           left=.10, right=.91, bottom=.065, top=.91)
    strip, ax, color_ax = [fig.add_subplot(grid[0, i]) for i in range(3)]
    display_rates = []
    for panel in panels:
        # Sample the full-resolution rates at image-pixel centers for raster display.
        display_columns = int(cfg.figure.width * cfg.figure.dpi)
        display_times = (np.arange(display_columns)+.5)/display_columns * panel['duration']
        columns = np.searchsorted(panel['edges']-panel['edges'][0], display_times, side='right')-1
        display_rates.append(panel['rates'][:, columns])
    source_ids = pd.Index(pd.concat([panel['units'] for panel in panels]).global_unit_id)
    order = source_ids.get_indexer(units.global_unit_id)
    if (order < 0).any():
        raise ValueError('A plotted unit is missing its firing-rate data')
    drift = units.drift_ptp.to_numpy()
    if total > 1:
        row_edges = np.r_[drift[0] + (drift[0]-drift[1])/2,
                          (drift[:-1]+drift[1:])/2,
                          drift[-1] + (drift[-1]-drift[-2])/2]
    else:
        row_edges = np.array([drift[0]+.5, drift[0]-.5])
    limits = (row_edges.min(), np.ceil(row_edges.max()/5)*5)
    mesh = ax.pcolormesh(np.linspace(0, 100, display_columns+1), row_edges,
                         np.ma.masked_invalid(np.vstack(display_rates)[order]),
                         cmap='viridis', norm=norm, shading='flat', rasterized=True)
    for row, group in enumerate(units.group):
        strip.add_patch(Rectangle((0, row_edges[row]), 1, row_edges[row+1]-row_edges[row],
                                  facecolor=cfg.group_colors[group], linewidth=0))
    ax.set(xlim=(0, 100), ylim=limits, yticks=[],
           xlabel='Elapsed behavior-session time (%)', xticks=[0, 25, 50, 75, 100])
    strip.set(xlim=(0, 1), ylim=limits, xticks=[])
    strip.yaxis.set_major_locator(MultipleLocator(5))
    strip.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    strip.tick_params(axis='y', length=3, pad=6, labelsize=9)
    strip.set_ylabel('drift_ptp', labelpad=12)
    for axis in (strip, ax):
        for spine in axis.spines.values():
            spine.set_visible(False)
    ticks = [norm.vmin] + [value for exponent in range(-4, 5) for factor in (1, 3)
                          if norm.vmin < (value := factor * 10.**exponent) <= norm.vmax]
    colorbar = fig.colorbar(mesh, cax=color_ax, label='Firing rate (Hz, log scale)', ticks=ticks)
    colorbar.set_ticklabels([f'≤{ticks[0]:g}'] + [f'{value:g}' for value in ticks[1:]])
    fig.suptitle(f'Tagged neurons · {cfg.bin_ms:g} ms bins · {cfg.window_minutes:g}-minute sliding mean',
                 y=.98, fontsize=16)
    fig.legend(handles=[Patch(facecolor=color, label=group) for group, color in cfg.group_colors.items()],
               loc='upper center', bbox_to_anchor=(.50, .957), ncol=4, frameon=False)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    panels, audit = collect_rates(cfg)
    tables, arrays, offset = [], {}, 0
    for session_index, panel in enumerate(panels):
        units, edges = panel['units'].copy(), panel['edges']
        offset += len(units)
        key = f'session_{session_index}'
        units['array_key'] = key
        units['array_row'] = np.arange(len(units))
        arrays[key+'_bin_edges_s'] = edges
        arrays[key+'_spike_counts'] = panel['counts'].astype(np.int32)
        arrays[key+'_bin_exposure_s'] = panel['exposure']
        arrays[key+'_window_exposure_s'] = panel['window_exposure']
        arrays[key+'_firing_rate_hz'] = panel['rates'].astype(np.float32)
        tables.append(units)
    data = pd.concat(tables, ignore_index=True)
    if data.global_unit_id.duplicated().any():
        raise ValueError('Repeated unit/session identities')
    data = data.sort_values([cfg.row_order.column, 'global_unit_id'],
                            ascending=[cfg.row_order.ascending, True]).reset_index(drop=True)
    data['plot_row'] = np.arange(len(data)) + 1
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output/'tagged_units.csv', index=False)
    np.savez_compressed(output/'tagged_firing_rates.npz', **arrays)
    audit.to_csv(output/'selection_audit.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    draw_heatmap(panels, data, cfg, output/'tagged_firing_rates.png')
    # Superseded five-minute long table must not be mistaken for the current rates.
    (output/'tagged_unit_firing_rates.csv').unlink(missing_ok=True)
    print(f'Saved {offset} tagged units from {len(panels)} sessions to {output}', flush=True)
