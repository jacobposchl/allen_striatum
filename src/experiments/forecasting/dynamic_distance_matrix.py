"""Recording-time distances between original continuous population states."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording


def create_figure(cfg, behavior_audit):
    require_compute()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.patches import Patch

    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    windows = pd.read_csv(source / 'coordinates.csv')
    states = np.load(source / 'cache/dynamic_latents.npy', mmap_mode='r')
    ratio = float(cfg.sample_step_s) / float(saved.stride_s)
    step = int(round(ratio))
    if step < 1 or not np.isclose(ratio, step):
        raise ValueError('Sampling step must be a positive multiple of the saved stride')
    if states.shape != (len(windows), saved.state_dim):
        raise ValueError('Latent cache does not match window metadata')
    start_s, end_s = behavior_audit['window_recording_s']
    last_minutes = cfg.get('last_behavior_minutes')
    interval = cfg.get('recording_minutes')
    if last_minutes is not None and interval is not None:
        raise ValueError('Choose either a recording interval or final behavior duration')
    if last_minutes is not None:
        if not 0 < float(last_minutes) * 60 <= end_s - start_s:
            raise ValueError('Requested duration must fit within the behavior interval')
        start_s = end_s - float(last_minutes) * 60
    if interval is not None:
        if len(interval) != 2:
            raise ValueError('Recording interval requires start and end minutes')
        requested_start, requested_end = np.asarray(interval, dtype=float) * 60
        if not start_s <= requested_start < requested_end <= end_s:
            raise ValueError('Recording interval must lie within behavior')
        start_s, end_s = float(requested_start), float(requested_end)
    cropped = last_minutes is not None or interval is not None
    rows = np.arange(0, len(windows), step)
    if cropped:
        rows = rows[(windows.context_start_s.to_numpy()[rows] >= start_s)
                    & (windows.time_s.to_numpy()[rows] <= end_s)]
    if len(rows) < 2:
        raise ValueError('At least two complete latent windows are required')
    sampled = windows.iloc[rows].copy()
    sampled.insert(0, 'source_row', rows)
    values = np.asarray(states[rows], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0):
        raise ValueError('Cosine distance requires finite, nonzero states')
    times = sampled.time_s.to_numpy()
    if not np.allclose(np.diff(times), cfg.sample_step_s):
        raise ValueError('Matrix time axis must be uniformly spaced')
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity or str(recording.path) != behavior_audit['source']:
            raise ValueError('Behavior and latent sources differ')
        origin = float(recording.info['origin_s'])
        domains = {name: recording.intervals(name) - origin for name in ['full', 'behavior', 'optotagging']}
    if np.any(sampled.context_start_s < domains['behavior'][0, 0]) or times[-1] > domains['behavior'][-1, 1]:
        raise ValueError('Latent windows extend outside behavior')
    print(f'Computing {len(values):,} × {len(values):,} cosine distances in {values.shape[1]}D', flush=True)
    distances = pairwise_distances(values, metric='cosine').astype(np.float32)
    if not np.allclose(distances, distances.T, atol=1e-6) or not np.allclose(np.diag(distances), 0):
        raise ValueError('Distance matrix must be symmetric with a zero diagonal')
    maximum = float(distances.max())
    color_max = float(cfg.get('color_max', maximum))
    if color_max < maximum:
        raise ValueError('Color limit would clip observed distances')
    color_scale = cfg.get('color_scale', 'linear')
    if color_scale not in ('linear', 'log'):
        raise ValueError('Color scale must be linear or log')
    if color_scale == 'log':
        positive = distances[distances > 0]
        if not len(positive):
            raise ValueError('Logarithmic colors require positive distances')
        color_min = float(positive.min())
        norm = LogNorm(vmin=color_min, vmax=color_max, clip=True)
        display = (f'Logarithmic colors from minimum positive distance {color_min} to {color_max}; '
                   'zero distances use the darkest color. Distance values are unchanged.')
    else:
        color_min = 0.0
        norm = Normalize(vmin=0, vmax=color_max)
        display = f'Linear color scale from 0 to {color_max}, no clipping.'
    output.mkdir(parents=True, exist_ok=False)
    sampled[['source_row', 'context_start_s', 'time_s', 'partition']].to_csv(output / 'matrix_windows.csv', index=False)
    domain_rows = [dict(domain=name, start_s=float(a), stop_s=float(b))
                   for name, intervals in domains.items() for a, b in intervals]
    pd.DataFrame(domain_rows).to_csv(output / 'recording_domains.csv', index=False)

    fig = plt.figure(figsize=(14, 17.5))
    # Keep all behavior and matrix x axes in the same horizontal position.
    grid = fig.add_gridspec(7, 1, left=.135, right=.92, bottom=.07, top=.945,
                           height_ratios=[1.2, 1.9, 1.25, 1.25, 8.7, .3, .7], hspace=.42)
    behavior_axes = [fig.add_subplot(grid[0])]
    behavior_axes.extend(fig.add_subplot(grid[i], sharex=behavior_axes[0]) for i in range(1, 4))
    for axis in behavior_axes[:3]:
        axis.tick_params(labelbottom=False)
    matrix_ax = fig.add_subplot(grid[4], sharex=behavior_axes[0])
    half_step = float(cfg.sample_step_s) / 120
    bounds = [times[0] / 60 - half_step, times[-1] / 60 + half_step]
    im = matrix_ax.imshow(distances, extent=[*bounds, *bounds], origin='lower', aspect='auto',
                          interpolation='nearest', cmap='viridis', norm=norm)
    end_min = end_s / 60
    start_min = start_s / 60 if cropped else 0
    matrix_ax.set(xlim=(start_min, end_min), ylim=(start_min, end_min), xlabel='Recording time (min)',
                  ylabel='Recording time (min)',
                  title=f'Dynamic latent distance · {len(values):,} × {len(values):,} time windows\n'
                        f'{saved.context_s:g} s of preceding activity per state · sampled every {cfg.sample_step_s:g} s')
    matrix_ax.title.set_fontsize(12)
    tick_step = 1 if end_min - start_min <= 10 else 5 if cropped else 10
    ticks = np.arange(np.ceil(start_min / tick_step) * tick_step, end_min + 1e-8, tick_step)
    matrix_ax.set_yticks(ticks)
    matrix_ax.set_xticks(ticks)
    position = matrix_ax.get_position()
    color_ax = fig.add_axes([.94, position.y0 + .15 * position.height, .016, .7 * position.height])
    color_label = ('Cosine distance · log scale · zero = darkest' if color_scale == 'log'
                   else 'Cosine distance · lower = more similar')
    fig.colorbar(im, cax=color_ax, label=color_label)

    domain_ax = fig.add_subplot(grid[6])
    palette = dict(full='#d8dce2', behavior='#4b9c94', optotagging='#bd8bcc')
    for name in ['full', 'behavior', 'optotagging']:
        for a, b in domains[name]:
            domain_ax.broken_barh([(a / 60, (b - a) / 60)], (.25, .5), facecolors=palette[name])
    domain_ax.plot([times[0] / 60, times[-1] / 60], [.9, .9], color='#263747', lw=2)
    domain_ax.plot(np.array([times[0], times[-1]]) / 60, [.9, .9], '|', color='#263747', markersize=8)
    domain_ax.set(xlim=(0, domains['full'][-1, 1] / 60), ylim=(0, 1.1), yticks=[],
                  xlabel='Full recording time (min) · expanded domain shown here',
                  title='Position of the matrix within the complete recording')
    domain_ax.title.set_fontsize(11)
    domain_ax.legend(handles=[Patch(color=palette['behavior'], label='Behavior'),
                              Patch(color=palette['optotagging'], label='Optotagging'),
                              Patch(color=palette['full'], label='Other recording time'),
                              plt.Line2D([], [], color='#263747', lw=2, label='Matrix time range')],
                     loc='lower center', bbox_to_anchor=(.5, 1.6), ncol=4, frameon=False, fontsize=9)
    domain_ax.spines[['top', 'left', 'right']].set_visible(False)
    title = ('Behavior and dynamic latent distances' if last_minutes is None
             else f'Last {float(last_minutes):g} minutes of behavior · latent distances')
    if interval is not None:
        title = f'Behavior minutes {start_min:g}–{end_min:g} · latent distances'
    if color_scale == 'log':
        title += ' (log colors)'
    fig.suptitle(f'745502 · 2024-12-10 · {title}',
                 y=.98, fontsize=17, weight='bold', color='#283748')
    fig.text(.135, .025, 'Distances use the original 32D states, before UMAP. Both matrix axes use context-end time.\n'
             'Behavior panels retain the uploaded figure’s definitions; the full-recording bar has its own time scale.',
             fontsize=9, color='#657080')
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_identity=saved.source_identity, checkpoint_sha256=saved.checkpoint_sha256,
                    feature_sha256=sha256(source / 'cache/dynamic_latents.npy'),
                    coordinates_sha256=sha256(source / 'coordinates.csv'),
                    distance='1 - dot(z_i,z_j)/(norm(z_i)*norm(z_j)); original 32D continuous states, no UMAP or centering',
                    sampling='Select every tenth saved 100-ms state by default; no averaging of embeddings. Time is context end.',
                    matrix_shape=list(distances.shape), distance_min=float(distances.min()), distance_max=maximum,
                    plotted_interval_s=[float(start_s), float(end_s)],
                    selection='When cropped, retain complete context windows within the requested behavior interval, on the original sampling grid.',
                    color_min=color_min,
                    display=display + ' Nearest-neighbor raster rendering.',
                    behavior_definitions=behavior_audit)
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    print(f'Observed cosine distance range: 0–{maximum:.4f}; full duration {domains["full"][-1, 1] / 60:.2f} min', flush=True)
    return fig, behavior_axes, output
