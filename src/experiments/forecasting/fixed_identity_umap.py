"""Label-free UMAP fits on exported population states, with descriptive colors."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.analysis import sha256


def scatter_map(ax, frame, coordinates, color, rate_norm, seed, palette=None, size=3):
    order = np.random.default_rng(seed).permutation(len(frame))
    points = frame.iloc[order]
    xy = coordinates[order]
    options = dict(s=size, alpha=.65, linewidths=0, rasterized=True)
    if color == 'session':
        scatter = ax.scatter(*xy.T, c=points.session_key.map(palette), **options)
    else:
        values = points.session_time_fraction if color == 'time' else points.population_rate_hz
        scatter = ax.scatter(*xy.T, c=values,
                             cmap='viridis' if color == 'time' else 'magma',
                             norm=Normalize(0, 1) if color == 'time' else rate_norm, **options)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return scatter


def add_colorbar(fig, ax, scatter, color):
    bar = fig.colorbar(scatter, ax=ax, orientation='horizontal', fraction=.05, pad=.09)
    if color == 'time':
        bar.set_ticks([0, .25, .5, .75, 1], labels=['0%', '25%', '50%', '75%', '100%'])
        bar.set_label('Elapsed time across the analyzed session')
    else:
        bar.set_ticks([value for value in [0, 1, 2, 5, 10, 20]
                       if scatter.norm.vmin <= value <= scatter.norm.vmax])
        bar.set_label('Population mean firing rate (Hz per neuron; log1p color scale)')
    bar.solids.set_alpha(1)


def plot_results(frame, pooled, local, output, cfg, context_s, stride_s):
    sessions = frame.session_key.unique()
    colors = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    palette = dict(zip(sessions, colors))
    labels = {key: f'{group.animal.iloc[0]} · {group.session.iloc[0][:10]}'
              for key, group in frame.groupby('session_key', sort=False)}
    rate_norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=frame.population_rate_hz.max())
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), layout='constrained')
    for ax, color, title in zip(axes.flat, ['session', 'rate', 'time'],
                                ['Session', 'Population firing rate', 'Session time']):
        scatter = scatter_map(ax, frame, pooled, color, rate_norm, cfg.seed, palette, size=1.2)
        ax.set_title(title, fontsize=15)
        if color != 'session':
            add_colorbar(fig, ax, scatter, color)
    axes[1, 1].axis('off')
    handles = [Line2D([], [], color=palette[key], marker='o', linestyle='', markersize=6,
                      label=labels[key]) for key in sessions]
    axes[1, 1].legend(handles=handles, loc='upper center', ncol=2, frameon=False,
                      title='Animal · session date', fontsize=9, title_fontsize=11)
    axes[1, 1].text(.05, .28,
                    f'{len(frame):,} windows · {len(sessions)} sessions · {frame.recording_id.nunique()} recordings\n'
                    f'Each dot: {context_s:g} s of population activity; stride {stride_s:g} s\n'
                    'Same pooled UMAP coordinates in all three panels.\n'
                    'Raw 32D states; Euclidean distance; no labels in the fit.\n'
                    'All exported train, probe, and test windows are shown.',
                    transform=axes[1, 1].transAxes, fontsize=10, linespacing=1.6, va='top')
    fig.suptitle('Dynamic population states · all sessions pooled', fontsize=20)
    fig.savefig(output / 'pooled_umap.png', dpi=180, facecolor='white')
    plt.close(fig)

    rows = int(np.ceil(len(sessions) / 4))
    overview, overview_axes = plt.subplots(rows, 4, figsize=(18, 3.4 * rows + 1.4))
    overview.subplots_adjust(left=.035, right=.98, top=.94, bottom=.075, hspace=.3, wspace=.2)
    session_links = []
    for ax, key in zip(overview_axes.flat, sessions):
        selected = frame.session_key.eq(key).to_numpy()
        part, coordinates = frame[selected], local[selected]
        title = f'{labels[key]} · {len(part):,} windows'
        scatter = scatter_map(ax, part, coordinates, 'time', rate_norm, cfg.seed, size=2)
        ax.set_title(title, fontsize=10)
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
        for axis, color, panel_title in zip(axes, ['time', 'rate'], ['Session time', 'Population firing rate']):
            artist = scatter_map(axis, part, coordinates, color, rate_norm, cfg.seed)
            add_colorbar(fig, axis, artist, color)
            axis.set_title(panel_title)
        fig.suptitle(f'{title}\nIndependent session UMAP · {context_s:g} s context, {stride_s:g} s stride', fontsize=15)
        relative = f'per_session/{key}.png'
        fig.savefig(output / relative, dpi=180, facecolor='white')
        plt.close(fig)
        session_links.append((title, relative))
    for ax in list(overview_axes.flat)[len(sessions):]:
        ax.axis('off')
    color_axis = overview.add_axes([.32, .033, .36, .012])
    bar = overview.colorbar(scatter, cax=color_axis, orientation='horizontal')
    bar.set_ticks([0, .25, .5, .75, 1], labels=['0%', '25%', '50%', '75%', '100%'])
    bar.set_label('Elapsed time across the analyzed session')
    bar.solids.set_alpha(1)
    overview.suptitle('Dynamic population states · separate UMAP for each session\n'
                      'Color: session time. Independently fitted axes are not aligned across panels.', fontsize=17)
    overview.savefig(output / 'per_session_overview.png', dpi=160, facecolor='white')
    plt.close(overview)
    return session_links


def run(cfg):
    import umap
    if cfg.cpu_threads < 1 or cfg.umap.neighbors < 2 or not 0 <= cfg.umap.min_dist <= 1:
        raise ValueError('Invalid UMAP or thread settings')
    source, output = Path(cfg.source).resolve(), Path(cfg.output).resolve()
    frame = pd.read_csv(source / 'dynamic_windows.csv')
    with np.load(source / 'cache/dynamic_states.npz') as saved:
        states = saved['states'].copy()
    if states.shape != (len(frame), 32) or not np.isfinite(states).all():
        raise ValueError('Dynamic states do not match the window table or contain nonfinite values')
    if frame.duplicated(['recording_id', 'start_bin']).any():
        raise ValueError('Duplicated recording windows')
    if not np.isfinite(frame[['context_start_source_s', 'forecast_start_source_s', 'population_rate_hz']]).all().all():
        raise ValueError('Nonfinite window times or rates')
    training = OmegaConf.load(source / 'config.yaml')
    context_s = training.model.time_bins * training.bin_size_s
    future_s = training.model.forecast_bins * training.bin_size_s
    if not np.allclose(frame.forecast_start_source_s - frame.context_start_source_s, context_s):
        raise ValueError('Window duration disagrees with the training configuration')
    frame['source_row'] = np.arange(len(frame))
    frame['session_key'] = frame.animal.astype(str) + '_' + frame.session
    grouped = frame.groupby('session_key', sort=False)
    low = grouped.context_start_source_s.transform('min')
    high = grouped.forecast_start_source_s.transform('max') + future_s
    # Source clocks were checked to be continuous across fragments of these sessions.
    frame['session_time_fraction'] = (frame.forecast_start_source_s - low) / (high - low)
    if grouped.size().min() <= cfg.umap.neighbors:
        raise ValueError('Too few points in a session for the requested neighborhood')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'per_session').mkdir()
    options = dict(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                   metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1)
    print(f'Fitting pooled UMAP: {len(frame):,} windows, {grouped.ngroups} sessions...', flush=True)
    pooled = umap.UMAP(**options).fit_transform(states)
    if not np.isfinite(pooled).all():
        raise ValueError('Nonfinite pooled coordinates')
    frame[['pooled_umap_1', 'pooled_umap_2']] = pooled
    # Save the costly pooled fit before the independent session fits.
    frame.to_csv(output / 'coordinates.csv', index=False)
    local = np.full_like(pooled, np.nan)
    for key, part in grouped:
        print(f'Fitting session UMAP: {key}, {len(part):,} windows', flush=True)
        local[part.index] = umap.UMAP(**options).fit_transform(states[part.index])
    if not np.isfinite(local).all():
        raise ValueError('Nonfinite per-session coordinates')
    frame[['session_umap_1', 'session_umap_2']] = local
    frame.to_csv(output / 'coordinates.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_windows_sha256=sha256(source / 'dynamic_windows.csv'),
                    source_states_sha256=sha256(source / 'cache/dynamic_states.npz'),
                    umap_version=umap.__version__, preprocessing='none',
                    fit_scope='all exported train/probe/test windows; no labels or subsampling',
                    session_time='context endpoint relative to the first context start and last forecast end; source clock',
                    per_session_fit='independent fits; multiple recordings in one session combined')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    links = plot_results(frame, pooled, local, output, cfg, context_s, training.evaluation.stride_s)
    page = ['<!doctype html><meta charset="utf-8"><title>Dynamic-state UMAPs</title>',
            '<style>body{font:16px/1.6 system-ui;max-width:1500px;margin:30px auto;padding:20px}'
            'img{max-width:100%}a{color:#17629b}section{margin:48px 0}</style>',
            '<h1>Dynamic population states with fixed NuCLR neuron identities</h1>',
            f'<p>Training finished: {training.epochs} epochs. {len(frame):,} windows across {grouped.ngroups} sessions '
            f'({frame.recording_id.nunique()} recording fragments). Each dot is one shared population state from '
            f'{context_s:g} s of activity, sampled every {training.evaluation.stride_s:g} s within retained time blocks. '
            f'The model forecasts the next {future_s * 1000:g} ms.</p>',
            f'<p>UMAP uses the raw 32-dimensional dynamic states, {escape(str(cfg.umap.metric))} distance, '
            f'{cfg.umap.neighbors} neighbors, minimum distance {cfg.umap.min_dist}, '
            f'and seed {cfg.seed}. All exported train/probe/test windows are included without subsampling. '
            'Session, firing-rate, and time labels only color the result. This is a descriptive visualization.</p>',
            '<p>The same pooled coordinates appear in all three pooled panels. Per-session maps are independently fitted, '
            'so their orientation and axis locations cannot be compared directly. Recording fragments from the same '
            'animal/session are combined. Time color spans the analyzed interval including gaps between fragments. '
            'The forecasting geometry was trained within recordings; overlap across sessions does not itself establish '
            'matched functional states.</p>',
            '<p><a href="coordinates.csv">All window coordinates and labels</a> · '
            '<a href="../index.html">Training and forecast evaluation</a></p>',
            '<h2>All sessions pooled</h2><a href="pooled_umap.png"><img src="pooled_umap.png"></a>',
            '<h2>All individual sessions</h2><a href="per_session_overview.png"><img src="per_session_overview.png"></a>']
    for title, relative in links:
        page.append(f'<section><h2>{escape(title)}</h2><a href="{relative}"><img loading="lazy" src="{relative}"></a></section>')
    (output / 'index.html').write_text('\n'.join(page))
    print(f'Completed: {output / "index.html"}', flush=True)
