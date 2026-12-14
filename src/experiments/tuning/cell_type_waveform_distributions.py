"""Pooled waveform distributions with explicit source-field harmonization."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import norm

from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask


PANELS = [
    ('trough_half_width_ms', 'Trough half-width', 'ms', 'Density (per ms)', False),
    ('trough_to_peak_ms', 'Trough-to-peak\ntime', 'ms', 'Density (per ms)', False),
    ('peak_trough_signed_ratio', 'Peak-to-trough\namplitude ratio', 'Signed ratio (P / T)',
     'Density (per ratio unit)', False),
    ('repolarization_uv_per_ms', 'Repolarization\nslope', 'µV/ms · log scale',
     'Density (per log₁₀ unit)', True),
    ('recovery_uv_per_ms', 'Recovery slope', 'µV/ms', 'Density (per µV/ms)', False),
    ('amplitude_uv', 'Waveform\namplitude', 'µV', 'Density (per µV)', False),
]


def harmonize_waveform_features(units, feature_sources):
    """Resolve source aliases and units, retaining the source column for each value."""
    features = pd.DataFrame(index=units.index)
    for target, candidates in feature_sources.items():
        values = pd.Series(np.nan, index=units.index)
        sources = pd.Series('', index=units.index, dtype='string')
        for candidate in candidates:
            if candidate.column not in units:
                continue
            raw = pd.to_numeric(units[candidate.column], errors='coerce')
            available = values.isna() & raw.notna()
            values.loc[available] = raw.loc[available] * candidate.scale
            sources.loc[available] = candidate.column
        features[target] = values
        features[target + '_source'] = sources
    return features


def collect_units(cfg):
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError(f'No recordings found in {cfg.recording_root}')
    frames, support = [], []
    for path in paths:
        with Recording(path) as recording:
            units = recording.units
            eligible = unit_filter_mask(units, cfg.unit_filters)
            selected = units.loc[eligible & units.ccf_acronym.isin(cfg.regions)
                                 & units.label.isin(cfg.labels)].copy()
            support.append(dict(recording=path.stem, source_identity=recording.identity,
                                source_units=len(units), quality_eligible=int(eligible.sum()),
                                plotted_units=len(selected)))
            if selected.empty:
                continue
            frame = selected[['global_unit_id', 'source_unit_row', 'animal', 'session',
                              'ccf_acronym', 'label', 'decoder_label', cfg.unit_filters.qc_field,
                              'drift_ptp']].rename(columns={'ccf_acronym': 'region'})
            frame['recording'] = path.stem
            frame['group'] = frame.region + '-' + frame.label
            frame = frame.join(harmonize_waveform_features(selected, cfg.feature_sources))
            frames.append(frame)
    if not frames:
        raise ValueError('No units meet the requested quality, anatomy, and label selection')
    data = pd.concat(frames, ignore_index=True)
    metrics = [panel[0] for panel in PANELS]
    if data.global_unit_id.duplicated().any():
        raise ValueError('Repeated unit identities')
    if not np.isfinite(data[metrics].to_numpy(float)).all():
        missing = (~np.isfinite(data[metrics])).sum().to_dict()
        raise ValueError(f'Nonfinite waveform values; no units were silently dropped: {missing}')
    for metric in ['trough_half_width_ms', 'trough_to_peak_ms',
                   'repolarization_uv_per_ms', 'amplitude_uv']:
        if not data[metric].gt(0).all():
            raise ValueError(f'Expected strictly positive {metric}')
    if not data.peak_trough_signed_ratio.lt(0).all():
        raise ValueError('Expected negative signed post-trough peak/trough ratios')
    if set(data.group) != set(cfg.group_colors):
        raise ValueError('Expected one nonempty group for each configured legend entry')
    return data, pd.DataFrame(support)


def draw_schematic(ax, kind):
    """Small illustrative waveform; it is not a trace from a selected unit."""
    sketch = ax.inset_axes([.70, 1.08, .30, .29])
    time = np.linspace(0, 1, 600)
    wave = -np.exp(-((time-.32)/.065)**2) + .5*np.exp(-((time-.59)/.13)**2)
    trough = int(np.argmin(wave))
    peak = trough + int(np.argmax(wave[trough:]))
    orange = '#e67e37'
    sketch.axhline(0, color='#d8dfe7', lw=.7)
    sketch.plot(time, wave, color='#294b66', lw=1.4)
    arrow = dict(arrowstyle='<->', color=orange, lw=1, shrinkA=0, shrinkB=0, mutation_scale=6)
    if kind == 'trough_half_width_ms':
        below = np.flatnonzero(wave < wave[trough]/2)
        sketch.annotate('', (time[below[0]], -.5), (time[below[-1]], -.5), arrowprops=arrow)
        sketch.text(.40, -.56, '½ height', color=orange, fontsize=6.5)
    elif kind == 'trough_to_peak_ms':
        sketch.annotate('', (time[trough], .72), (time[peak], .72), arrowprops=arrow)
        sketch.scatter(time[[trough, peak]], wave[[trough, peak]], s=8, color=orange, zorder=3)
        sketch.text(.44, .80, 'time', color=orange, fontsize=6.5, ha='center')
    elif kind == 'peak_trough_signed_ratio':
        sketch.annotate('', (.15, 0), (.15, wave[trough]), arrowprops=arrow)
        sketch.annotate('', (.81, 0), (.81, wave[peak]), arrowprops=arrow)
        sketch.text(.08, -.55, 'T', color=orange, fontsize=6.5)
        sketch.text(.86, .23, 'P', color=orange, fontsize=6.5)
    elif kind in ['repolarization_uv_per_ms', 'recovery_uv_per_ms']:
        selected = ((time > .34) & (time < .40) if kind.startswith('repolarization')
                    else (time > .62) & (time < .76))
        sketch.plot(time[selected], wave[selected], color=orange, lw=2.5)
        sketch.text(.63, -.65, 'rise' if kind.startswith('repolarization') else 'return',
                    color=orange, fontsize=6.5, ha='center')
    else:
        sketch.annotate('', (.91, wave[trough]), (.91, wave[peak]), arrowprops=arrow)
    sketch.set(xlim=(-.03, 1.03), ylim=(-1.25, 1), xticks=[], yticks=[])
    for spine in sketch.spines.values():
        spine.set_visible(True)
        spine.set_color('#e3e8ef')
        spine.set_linewidth(.7)


def draw_distributions(data, cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#90979e', 'axes.linewidth': .8,
                         'xtick.color': '#454b51', 'ytick.color': '#454b51'})
    fig, axes = plt.subplots(2, 3, figsize=(cfg.figure.width, cfg.figure.height))
    fig.subplots_adjust(left=.07, right=.975, bottom=.08, top=.80, wspace=.30, hspace=.90)
    handles = [Line2D([0], [0], color=color, lw=2.5,
                      label=f'{group} (n = {int(data.group.eq(group).sum())})')
               for group, color in cfg.group_colors.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .985),
               ncol=len(handles), frameon=False, columnspacing=2.4, handlelength=2.5, fontsize=12)
    summaries = []
    for index, (ax, (metric, title, xlabel, ylabel, log_scale)) in enumerate(zip(axes.flat, PANELS)):
        pooled = data[metric].to_numpy(float)
        transformed = np.log10(pooled) if log_scale else pooled
        scale = min(np.std(transformed, ddof=1), np.subtract(*np.percentile(transformed, [75, 25]))/1.349)
        if scale <= 0:
            scale = np.std(transformed, ddof=1)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'No usable variation for KDE: {metric}')
        bandwidth = .9 * scale * len(pooled)**(-.2) * cfg.kde.bandwidth_adjust
        lower = transformed.min() - cfg.kde.tail_bandwidths * bandwidth
        upper = transformed.max() + cfg.kde.tail_bandwidths * bandwidth
        boundary = (0 if metric in ['trough_half_width_ms', 'trough_to_peak_ms', 'amplitude_uv']
                    else None)
        if boundary is not None:
            lower = max(boundary, lower)
        grid = np.linspace(lower, upper, cfg.kde.grid_points)
        plotted_grid = 10**grid if log_scale else grid
        for group_index, (group, color) in enumerate(cfg.group_colors.items()):
            values = data.loc[data.group.eq(group), metric].to_numpy(float)
            samples = np.log10(values) if log_scale else values
            density = norm.pdf((grid[:, None] - samples)/bandwidth).mean(axis=1)/bandwidth
            if boundary is not None:
                density += norm.pdf((grid[:, None] + samples)/bandwidth).mean(axis=1)/bandwidth
            area = float(np.trapezoid(density, grid))
            if abs(area - 1) > .005:
                raise ValueError(f'KDE integration failed for {metric}, {group}: {area}')
            ax.plot(plotted_grid, density, lw=2.2, color=color)
            ax.fill_between(plotted_grid, density, color=color, alpha=.045)
            ax.plot(values, np.full(len(values), .012 + .019*group_index), '|', color=color,
                    markersize=4.5, markeredgewidth=.9, alpha=.65, transform=ax.get_xaxis_transform())
            summaries.append(dict(feature=metric, group=group, n=len(values),
                                  sessions=data.loc[data.group.eq(group), 'recording'].nunique(),
                                  minimum=values.min(), q25=np.quantile(values, .25), median=np.median(values),
                                  q75=np.quantile(values, .75), maximum=values.max(),
                                  kde_bandwidth=bandwidth, density_in_log10_space=log_scale,
                                  displayed_density_integral=area))
        if log_scale:
            ax.set_xscale('log')
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set(xlim=(plotted_grid[0], plotted_grid[-1]), ylim=(0, None), xlabel=xlabel, ylabel=ylabel)
        ax.tick_params(labelsize=10, length=3)
        ax.grid(axis='y', color='#e7e9ec', linewidth=.7, zorder=0)
        ax.set_axisbelow(True)
        ax.text(-.10, 1.21, chr(65+index), transform=ax.transAxes, fontsize=15, weight='bold', va='center')
        ax.text(0, 1.21, title, transform=ax.transAxes, fontsize=16, va='center', linespacing=1.2)
        draw_schematic(ax, metric)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)
    return pd.DataFrame(summaries)


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    if cfg.kde.bandwidth_adjust <= 0 or cfg.kde.grid_points < 100 or cfg.kde.tail_bandwidths < 3:
        raise ValueError('KDE requires a positive bandwidth, at least 100 grid points, and >=3 tail bandwidths')
    data, support = collect_units(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    summaries = draw_distributions(data, cfg, output/'cell_type_waveform_distributions.png')
    data.to_csv(output/'unit_waveform_features.csv', index=False)
    support.to_csv(output/'session_support.csv', index=False)
    summaries.to_csv(output/'distribution_summary.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    print(data.groupby('group').agg(units=('global_unit_id', 'size'),
                                   sessions=('recording', 'nunique')).to_string())
    print(f'Saved {output / "cell_type_waveform_distributions.png"}')
