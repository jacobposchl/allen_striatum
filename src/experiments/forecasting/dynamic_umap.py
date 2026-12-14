"""Descriptive UMAP of causal population states; behavioral labels only color points."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.data import ForecastRecording
from src.models.population_forecast import PopulationForecastNuCLR


BACKGROUND = 'Not in trial'
UNKNOWN = 'No response / invalid trial'


def label_windows(times, trials):
    """Assign cue-inclusive, stop-exclusive intervals at each context endpoint.

    Choice/reward are retrospective labels for the whole cue-to-end interval;
    they do not assert that the choice or reward occurred before a given point.
    """
    frame = pd.DataFrame(dict(time_s=np.asarray(times, float), trial_index=-1,
                              choice=BACKGROUND, outcome=BACKGROUND))
    ordered = trials.sort_values('goCue_start_time')
    previous_stop = -np.inf
    for trial in ordered.itertuples():
        if not np.isfinite([trial.goCue_start_time, trial.stop_time]).all():
            continue
        if trial.stop_time <= trial.goCue_start_time:
            raise ValueError('Trial end must follow the go cue')
        if trial.goCue_start_time < previous_stop:
            raise ValueError('Overlapping cue-to-end trial intervals')
        previous_stop = trial.stop_time
        selected = (frame.time_s >= trial.goCue_start_time) & (frame.time_s < trial.stop_time)
        frame.loc[selected, 'trial_index'] = trial.stored_trial_index
        frame.loc[selected, ['choice', 'outcome']] = UNKNOWN
        if trial.usable and trial.animal_response in (0, 1):
            frame.loc[selected, 'choice'] = 'Left' if trial.animal_response == 0 else 'Right'
            if trial.rewarded in (0, 1):
                frame.loc[selected, 'outcome'] = 'Rewarded' if trial.rewarded else 'Unrewarded'
    return frame


def plot_maps(frame, output, *, title, stride_s, context_s, seed,
              colors=('time', 'choice', 'outcome'), trial_only=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    order = np.random.default_rng(seed).permutation(len(frame))
    points = frame.iloc[order]
    limits = [(frame[name].min(), frame[name].max()) for name in ['umap_1', 'umap_2']]
    palettes = dict(choice={BACKGROUND: '#c8cdd3', 'Left': '#246db4', 'Right': '#e07b27', UNKNOWN: '#72787e'},
                    outcome={BACKGROUND: '#c8cdd3', 'Rewarded': '#248c69', 'Unrewarded': '#a74f95', UNKNOWN: '#72787e'})

    def draw(axis, color):
        axis.set(xlabel='UMAP 1', ylabel='UMAP 2')
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_xticks([])
        axis.set_yticks([])
        for setter, (low, high) in zip([axis.set_xlim, axis.set_ylim], limits):
            padding = .035 * (high - low)
            setter(low - padding, high + padding)
        axis.set_aspect('equal', adjustable='box')
        if color in ('time', 'firing_rate'):
            time_color = color == 'time'
            values = points.relative_behavior_time if time_color else points.population_rate_hz
            scatter = axis.scatter(points.umap_1, points.umap_2, c=values,
                                   cmap='viridis' if time_color else 'magma',
                                   vmin=0 if time_color else float(values.min()),
                                   vmax=1 if time_color else float(values.max()),
                                   s=2, alpha=.7, linewidths=0)
            bar = axis.figure.colorbar(scatter, ax=axis, orientation='horizontal', fraction=.055, pad=.07)
            if time_color:
                bar.set_ticks([0, .25, .5, .75, 1], labels=['0%', '25%', '50%', '75%', '100%'])
            bar.set_label('Relative time in behavioral recording' if time_color else 'Population mean firing rate (Hz per unit)')
            bar.solids.set_alpha(1)
            axis.set_title('Recording time' if time_color else 'Mean firing rate', fontsize=15, pad=12)
        else:
            palette = palettes[color]
            axis.scatter(points.umap_1, points.umap_2, c=points[color].map(palette),
                         s=2, alpha=.7, linewidths=0)
            handles = [Line2D([], [], marker='o', linestyle='', markersize=5,
                              color=value, label=f'{name} ({frame[color].eq(name).sum():,})')
                       for name, value in palette.items() if frame[color].eq(name).any()]
            axis.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.035),
                        ncol=2, frameon=False, fontsize=9, columnspacing=1)
            axis.set_title('Trial choice' if color == 'choice' else 'Trial reward outcome', fontsize=15, pad=12)

    description = ('UMAP fitted only to valid choice/outcome trial windows; background and invalid trials excluded.'
                   if trial_only else 'All behavioral windows; original UMAP coordinates retained for recoloring.')
    footer = (f'{len(frame):,} points · one shared population state per {stride_s * 1000:g} ms · '
              f'{context_s:g} s preceding activity per point\n'
              'In trial = go cue to trial end. Choice and outcome label the entire trial interval.\n'
              + description)
    if len(colors) > 1:
        fig, axes = plt.subplots(1, len(colors), figsize=(6 * len(colors), 7.6))
        fig.subplots_adjust(left=.035, right=.985, top=.86, bottom=.24, wspace=.17)
        for axis, color in zip(axes, colors):
            draw(axis, color)
        fig.suptitle(title, fontsize=19, y=.965)
        fig.text(.5, .035, footer, ha='center', va='bottom', fontsize=10, color='#454b52', linespacing=1.6)
        fig.savefig(output / 'dynamic_umap_panels.png', dpi=200, facecolor='white')
        plt.close(fig)
    for color in colors:
        fig, axis = plt.subplots(figsize=(8, 8))
        fig.subplots_adjust(left=.08, right=.95, top=.87, bottom=.21)
        draw(axis, color)
        fig.suptitle(title, fontsize=14, y=.965)
        fig.text(.5, .025, f'{context_s:g} s preceding activity per point; sampled every {stride_s * 1000:g} ms.\n'
                 + ('Valid trials only; UMAP refitted after filtering.' if trial_only
                  else 'Full behavioral period; shared UMAP coordinates across colors.'),
                 ha='center', fontsize=9, color='#454b52')
        fig.savefig(output / f'dynamic_umap_{color}.png', dpi=200, facecolor='white')
        plt.close(fig)


def run(cfg):
    require_compute()
    if min(cfg.batch_size, cfg.cpu_threads, cfg.stride_s) <= 0:
        raise ValueError('Batch size, threads, and stride must be positive')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = Path(cfg.checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    data = ForecastRecording(training, cfg.recording)
    key = data.info['id']
    expected = saved['recordings'][key]
    if (data.source_identity != expected['source_identity']
            or data.units.source_unit_row.to_list() != expected['source_unit_rows']):
        raise ValueError('Recording identity or units differ from the trained model')
    step = int(round(cfg.stride_s / data.bin_size))
    if step < 1 or not np.isclose(step * data.bin_size, cfg.stride_s):
        raise ValueError('Stride must be an integer multiple of the spike bin size')
    if cfg.umap.neighbors < 2 or not 0 <= cfg.umap.min_dist <= 1:
        raise ValueError('Invalid UMAP settings')
    ends = np.arange(data.context_bins, data.counts.shape[1], step)
    if len(ends) <= cfg.umap.neighbors:
        raise ValueError('Too few windows for the requested UMAP neighborhood')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'], strict=True)
    print(f'Encoding {len(ends):,} windows from {len(data.units)} CP/ACB units; {key}', flush=True)
    states = []
    with torch.inference_mode():
        for start in range(0, len(ends), cfg.batch_size):
            counts = data.windows(ends[start:start + cfg.batch_size], cfg.device)
            states.append(model(counts).population_state.cpu().numpy())
    states = np.concatenate(states)
    if not np.isfinite(states).all():
        raise ValueError('Nonfinite dynamic latents')
    np.save(output / 'cache' / 'dynamic_latents.npy', states)
    times = data.origin + ends * data.bin_size
    frame = label_windows(times, data.trials)
    frame['context_start_s'] = times - data.context_bins * data.bin_size
    frame['relative_behavior_time'] = (times - data.origin) / (data.counts.shape[1] * data.bin_size)
    frame['relative_recording_time'] = times / float(data.info['clock']['duration_s'])
    frame['partition'] = 'boundary_gap'
    for interval in data.partitions.itertuples():
        valid = (ends - data.context_bins >= interval.start_bin) & (ends <= interval.stop_bin)
        frame.loc[valid, 'partition'] = interval.partition
    # Fit on raw 32D states with the configured distance metric. No labels or
    # per-dimension scaling enter UMAP, and the same coordinates serve all colors.
    import umap
    print('Fitting one label-free UMAP of the dynamic states...', flush=True)
    coordinates = umap.UMAP(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                            metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1).fit_transform(states)
    if coordinates.shape != (len(frame), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    frame['umap_1'], frame['umap_2'] = coordinates.T
    frame.to_csv(output / 'coordinates.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_sha256=sha256(checkpoint), checkpoint_epoch=saved['epoch'],
                    source_identity=data.source_identity, recording_id=key,
                    context_s=data.context_bins * data.bin_size, points=len(frame),
                    units=len(data.units), state_dim=states.shape[1], umap_version=umap.__version__,
                    latent_preprocessing='none', trial_interval='[go_cue, trial_end)',
                    point_timestamp='context end', relative_time_color='fraction of analyzed behavioral period',
                    behavior_start_s=float(data.origin), behavior_stop_s=float(data.origin + data.counts.shape[1] * data.bin_size))
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    date = pd.Timestamp(data.info['session'][:10]).strftime('%B %d')
    plot_maps(frame, output, title=f'{date} · dynamic population latents · animal {data.info["animal"]}',
              stride_s=cfg.stride_s, context_s=data.context_bins * data.bin_size, seed=cfg.seed)
    print(frame.groupby(['choice', 'outcome']).size().to_string(), flush=True)
    print(f'Saved UMAP figures and coordinates: {output}', flush=True)


def refine_maps(source, output=None):
    """Recolor a saved full map by rate and fit a new map to its valid trial subset."""
    require_compute()
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = Path(cfg.checkpoint)
    if sha256(checkpoint) != cfg.checkpoint_sha256:
        raise ValueError('Checkpoint changed since the original UMAP')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    data = ForecastRecording(OmegaConf.create(saved['config']), cfg.recording)
    expected = saved['recordings'][data.info['id']]
    if (data.source_identity != cfg.source_identity
            or data.units.source_unit_row.to_list() != expected['source_unit_rows']):
        raise ValueError('Recording or unit selection changed since the original UMAP')
    frame = pd.read_csv(source / 'coordinates.csv')
    states = np.load(source / 'cache' / 'dynamic_latents.npy')
    if states.shape != (len(frame), cfg.state_dim) or not np.isfinite(states).all():
        raise ValueError('Cached dynamic latents do not match the point table')
    ends = np.rint((frame.time_s.to_numpy() - data.origin) / data.bin_size).astype(int)
    if (np.any(ends < data.context_bins) or np.any(ends > data.counts.shape[1])
            or not np.allclose(data.origin + ends * data.bin_size, frame.time_s, rtol=0, atol=1e-7)
            or not np.allclose(frame.context_start_s, frame.time_s - cfg.context_s, rtol=0, atol=1e-7)):
        raise ValueError('Cached window timestamps do not match the source bin grid')
    # Sum across all selected SUA/MUA units, including units with zero spikes.
    population_counts = data.counts.sum(axis=0, dtype=np.int64)
    cumulative = np.concatenate(([0], np.cumsum(population_counts, dtype=np.int64)))
    frame['population_rate_hz'] = (cumulative[ends] - cumulative[ends - data.context_bins]) / (len(data.units) * cfg.context_s)
    frame['source_row'] = np.arange(len(frame))
    keep = frame.choice.isin(['Left', 'Right']) & frame.outcome.isin(['Rewarded', 'Unrewarded'])
    if keep.sum() <= cfg.umap.neighbors:
        raise ValueError('Too few valid trial windows to fit UMAP')
    # Check labels against the original trial audit before using them to select points.
    checked = label_windows(frame.time_s.to_numpy(), data.trials)
    if not np.array_equal(frame[['choice', 'outcome']], checked[['choice', 'outcome']]):
        raise ValueError('Cached behavioral labels disagree with the trial audit')
    output = Path(output) if output is not None else source / 'rate_and_trial_only'
    output.mkdir(parents=True, exist_ok=False)
    trial_output = output / 'trial_only'
    trial_output.mkdir()
    frame.to_csv(output / 'coordinates_with_rate.csv', index=False)
    date = pd.Timestamp(data.info['session'][:10]).strftime('%B %d')
    title = f'{date} · dynamic population latents · animal {data.info["animal"]}'
    plot_maps(frame, output, title=title, stride_s=cfg.stride_s, context_s=cfg.context_s,
              seed=cfg.seed, colors=('firing_rate',))
    import umap
    filtered = frame.loc[keep].copy()
    print(f'Fitting a fresh UMAP on {len(filtered):,} valid trial windows from {filtered.trial_index.nunique()} trials...', flush=True)
    coordinates = umap.UMAP(n_neighbors=int(cfg.umap.neighbors), min_dist=float(cfg.umap.min_dist),
                            metric=cfg.umap.metric, random_state=int(cfg.seed), n_jobs=1).fit_transform(states[keep])
    if coordinates.shape != (len(filtered), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid filtered UMAP coordinates')
    filtered['umap_1'], filtered['umap_2'] = coordinates.T
    filtered.to_csv(trial_output / 'coordinates.csv', index=False)
    plot_maps(filtered, trial_output, title=f'{date} · valid trials only · new UMAP fit',
              stride_s=cfg.stride_s, context_s=cfg.context_s, seed=cfg.seed,
              colors=('choice', 'outcome'), trial_only=True)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_umap=str(source.resolve()), output=str(output.resolve()),
                    source_coordinates_sha256=sha256(source / 'coordinates.csv'),
                    source_latents_sha256=sha256(source / 'cache' / 'dynamic_latents.npy'),
                    valid_trial_points=int(keep.sum()), excluded_points=int((~keep).sum()),
                    valid_trials=int(filtered.trial_index.nunique()),
                    rate_definition='total spikes in preceding context / context seconds / all selected units',
                    rate_scale='linear Hz per unit, full observed range; no clipping',
                    subset_definition='choice in [Left, Right] and outcome in [Rewarded, Unrewarded]',
                    filtered_fit='fresh UMAP on raw cached states; same parameters as original',
                    umap_version=umap.__version__)
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    print(f'Population mean firing rate range: {frame.population_rate_hz.min():.3f}–{frame.population_rate_hz.max():.3f} Hz/unit', flush=True)
    print(filtered.groupby(['choice', 'outcome']).size().to_string(), flush=True)
    print(f'Saved rate and filtered-trial figures: {output}', flush=True)
