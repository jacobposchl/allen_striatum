"""Cue-aligned regular NuCLR embeddings on the existing neuron–trial cohort."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from umap import UMAP

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.trial_embedding_diagnostics import plot_summary


def plot_trial_metadata(cfg):
    """Recolor the saved joint trial UMAP without fitting or averaging points."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D

    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source.parent / 'config.yaml')
    joint_cfg = OmegaConf.load(source / 'config.yaml')
    if saved.checkpoint_identity != joint_cfg.checkpoint_identity:
        raise ValueError('Joint UMAP and embedding checkpoints differ')
    frame = pd.read_csv(source / 'trial_condition_umap_coordinates.csv')
    original_xy = frame[['umap_1', 'umap_2']].to_numpy(copy=True)
    units = pd.read_csv(Path(saved.source) / 'units.csv')
    trials = pd.read_csv(Path(saved.source) / 'trials.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any() or not units.id.is_unique:
        raise ValueError('Expected unique unit IDs and neuron–trial pairs')
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_allclose(frame.cue_time_s, trials.goCue_start_time.to_numpy()[ti])
    with np.load(source.parent / 'cache/cue_embeddings.npz') as cache:
        np.testing.assert_array_equal(cache['unit_id'], units.id)
        np.testing.assert_array_equal(cache['stored_trial_index'], trials.stored_trial_index)
        np.testing.assert_array_equal(frame.cue_window_spike_count, cache['phase_counts'][ti, ui].sum(-1))
    if not frame.cue_window_spike_count.gt(0).all() or not np.isfinite(original_xy).all():
        raise ValueError('Expected finite coordinates and nonzero-spike windows')
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording differs from cached data')
        current_units = recording.units.iloc[units.source_unit_row]
        np.testing.assert_array_equal(current_units.global_unit_id, units.global_unit_id)
        np.testing.assert_allclose(current_units[['ccf_ml', 'ccf_ap', 'ccf_dv']],
                                   units[['ccf_ml', 'ccf_ap', 'ccf_dv']], equal_nan=True)
    duration = float(saved.before_s + saved.after_s)
    frame['window_rate_hz'] = frame.cue_window_spike_count / duration
    frame['recording_minute'] = frame.cue_time_s / 60
    frame['cell_type'] = units.label.to_numpy()[ui]
    frame['region'] = units.ccf_acronym.to_numpy()[ui]
    for axis in ('ml', 'ap', 'dv'):
        frame[f'ccf_{axis}_mm'] = pd.to_numeric(units[f'ccf_{axis}'], errors='coerce').to_numpy()[ui] / 1000
    palettes = {
        'cell_type': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'},
        'region': {'CP': '#c99419', 'ACB': '#334b62'},
    }
    columns = [
        ('window_rate_hz', 'Firing rate (Hz)'), ('recording_minute', 'Recording time (min)'),
        ('cell_type', 'Recorded cell type'), ('region', 'Brain region'),
        ('ccf_ml_mm', 'Medial–lateral CCF (mm)'), ('ccf_ap_mm', 'Anterior–posterior CCF (mm)'),
        ('ccf_dv_mm', 'Dorsal–ventral CCF (mm)'),
    ]
    norms = {
        'window_rate_hz': LogNorm(frame.window_rate_hz.min(), frame.window_rate_hz.max()),
        'recording_minute': Normalize(0, max(15, np.ceil(frame.recording_minute.max() / 15) * 15)),
    }
    for axis in ('ml', 'ap', 'dv'):
        field = f'ccf_{axis}_mm'
        valid = frame.loc[np.isfinite(frame[field]), field]
        if valid.empty:
            raise ValueError(f'No valid {axis.upper()} coordinates')
        norms[field] = Normalize(valid.min(), valid.max())
    cmap = matplotlib.colormaps['viridis'].copy()
    cmap.set_bad('#bdbdbd')
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig = plt.figure(figsize=tuple(cfg.figure_size))
    grid = fig.add_gridspec(2, 8, left=.035, right=.985, bottom=.13, top=.86, hspace=.38, wspace=.48)
    locations = [(0, 0), (0, 2), (0, 4), (0, 6), (1, 1), (1, 3), (1, 5)]
    low, high = original_xy.min(0), original_xy.max(0)
    padding = (high - low) * .05
    axes = []
    for (field, title), (row, column) in zip(columns, locations):
        cell = grid[row, column:column + 2].subgridspec(2, 1, height_ratios=[.1, 1], hspace=.15)
        header, ax = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
        header.set_title(title, fontsize=17, pad=13)
        if field in palettes:
            palette = palettes[field]
            if not part[field].isin(palette).all():
                raise ValueError(f'Unexpected {field} label')
            header.axis('off')
            header.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=label)
                                   for label, color in palette.items()], loc='center',
                          ncol=len(palette), frameon=False, fontsize=13)
            ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palette),
                       s=float(cfg.point_size), alpha=.8, linewidths=0)
        else:
            bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norms[field], cmap=cmap),
                               cax=header, orientation='horizontal')
            bar.ax.tick_params(labelsize=12, length=3, pad=2)
            if field == 'window_rate_hz':
                ticks = [v for v in [.3, 1, 3, 10, 30, 100, 300] if norms[field].vmin <= v <= norms[field].vmax]
                bar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
                bar.minorticks_off()
            elif field == 'recording_minute':
                bar.set_ticks(np.arange(0, norms[field].vmax + 1, 15))
            ax.scatter(part.umap_1, part.umap_2, c=part[field], cmap=cmap, norm=norms[field],
                       s=float(cfg.point_size), linewidths=0, plotnonfinite=True)
        ax.set(xticks=[], yticks=[], xlim=(low[0] - padding[0], high[0] + padding[0]),
               ylim=(low[1] - padding[1], high[1] + padding[1]))
        ax.spines[['top', 'right']].set_visible(False)
        axes.append(ax)
    for ax in axes[1:]:
        np.testing.assert_array_equal(ax.get_xlim(), axes[0].get_xlim())
        np.testing.assert_array_equal(ax.get_ylim(), axes[0].get_ylim())
    missing = frame[['ccf_ml_mm', 'ccf_ap_mm', 'ccf_dv_mm']].isna().any(axis=1).sum()
    fig.suptitle('December 10 · Regular NuCLR · Individual neuron–trial embeddings', fontsize=25, y=.975)
    fig.text(.5, .935, f'{len(frame):,} points · Saved joint UMAP coordinates unchanged · No trial averaging',
             ha='center', fontsize=18)
    fig.text(.04, .065,
             f'One point = one neuron on one trial. Firing rate = spikes in −{saved.before_s:g} to +{saved.after_s:g} s / {duration:g} s; logarithmic colors.\n'
             'Recording time = cue time from recording origin. CCF coordinates are raw atlas positions in millimeters; linear color scales.\n'
             f'Zero-spike windows excluded. Identical points, axis limits, and drawing order in every panel. Missing CCF coordinates: {missing:,} points (gray).',
             fontsize=13, linespacing=1.6)
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], original_xy)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'trial_umap_metadata.csv', index=False)
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.window_duration_s = duration
    OmegaConf.save(cfg, output / 'config.yaml')
    figure_path = output / 'trial_umap_metadata.png'
    fig.savefig(figure_path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Saved {figure_path}; {len(frame):,} unchanged points; {missing} missing CCF points.', flush=True)
    print(frame[['window_rate_hz', 'recording_minute', 'ccf_ml_mm', 'ccf_ap_mm', 'ccf_dv_mm']].agg(['min', 'max']).to_string())


def plot_trial_conditions(cfg):
    """Fit all retained individual trial embeddings jointly, then recolor them."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    cache_cfg = OmegaConf.load(source / 'cache/config.yaml')
    for field in ('checkpoint_identity', 'source_identity', 'input_counts_sha256'):
        if saved[field] != cache_cfg[field]:
            raise ValueError(f'Embedding cache differs from source provenance: {field}')
    frame = pd.read_csv(source / 'trial_neuron_umap_coordinates.csv')
    trials = pd.read_csv(Path(saved.source) / 'trials.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected unique neuron–trial points')
    with np.load(source / 'cache/cue_embeddings.npz') as cache:
        ui = pd.Series(np.arange(len(cache['unit_id'])), index=cache['unit_id']).loc[frame.unit_id].to_numpy()
        ti = pd.Series(np.arange(len(cache['stored_trial_index'])),
                       index=cache['stored_trial_index']).loc[frame.stored_trial_index].to_numpy()
        np.testing.assert_array_equal(cache['stored_trial_index'], trials.stored_trial_index)
        np.testing.assert_array_equal(frame[['pre_spikes', 'post_spikes']], cache['phase_counts'][ti, ui])
        vectors = cache['embedding'][ti, ui].copy()
    if not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Zero-spike neuron–trial windows must be excluded')
    np.testing.assert_array_equal(frame.cue_window_spike_count, frame.pre_spikes + frame.post_spikes)
    np.testing.assert_allclose(frame.cue_time_s, trials.goCue_start_time.to_numpy()[ti])
    frame['choice'] = np.where(trials.animal_response.to_numpy()[ti] == 0, 'Left', 'Right')
    frame['outcome'] = np.where(trials.rewarded.to_numpy()[ti] == 1, 'Reward', 'Omission')
    np.testing.assert_array_equal(frame.condition, frame.choice.str.lower() + '_' + frame.outcome.str.lower())
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError('Invalid trial embeddings')
    vectors /= norms
    print(f'Fitting one joint UMAP to {len(frame):,} individual neuron–trial embeddings; no averaging.', flush=True)
    coordinates = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist), metric='cosine',
                       random_state=int(cfg.seed), n_jobs=1).fit_transform(vectors)
    if coordinates.shape != (len(frame), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    frame['umap_1'], frame['umap_2'] = coordinates.T
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'trial_condition_umap_coordinates.csv', index=False)
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.input_counts_sha256 = saved.input_counts_sha256
    cfg.embedding_window_s = [-float(saved.before_s), float(saved.after_s)]
    cfg.point_selection = 'Same retained nonzero-spike neuron–trial points as the preceding non-averaged figure'
    OmegaConf.save(cfg, output / 'config.yaml')

    palettes = {
        'choice': {'Left': '#0072b2', 'Right': '#d55e00'},
        'outcome': {'Reward': '#009e73', 'Omission': '#7b3294'},
        'condition': {'left_reward': '#0072b2', 'left_omission': '#56b4e9',
                      'right_reward': '#d55e00', 'right_omission': '#e8b15d'},
    }
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig, axes = plt.subplots(1, 3, figsize=tuple(cfg.figure_size), sharex=True, sharey=True)
    for ax, field, title in zip(axes, palettes, ['Choice', 'Reward versus omission', 'Choice × outcome']):
        palette = palettes[field]
        if not part[field].isin(palette).all():
            raise ValueError(f'Unexpected {field} label')
        ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palette),
                   s=float(cfg.point_size), alpha=.8, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=color,
                          label=name.replace('_', ' ').capitalize()) for name, color in palette.items()]
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01),
                  ncol=len(palette), frameon=False, fontsize=12, columnspacing=1)
        ax.set_title(title, fontsize=17, pad=44)
        ax.set(xlabel='UMAP 1', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('UMAP 2')
    fig.suptitle('December 10 · Regular NuCLR · Individual neuron–trial embeddings\n'
                 f'{len(frame):,} points · One shared UMAP · No trial averaging', fontsize=21, y=.97)
    fig.subplots_adjust(left=.035, right=.99, bottom=.18, top=.77, wspace=.06)
    fig.text(.04, .075,
             'One point = one neuron on one trial; embedding window: −0.5 to +3 s around cue. Zero-spike windows excluded.\n'
             'All four conditions fitted together in the original 128D embedding space. Identical points, coordinates, and drawing order in each column.\n'
             'Neuron–trial selection matches the preceding non-averaged figure.', fontsize=12, linespacing=1.5)
    figure_path = output / 'trial_condition_umap.png'
    fig.savefig(figure_path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(frame.groupby('condition').size().to_string(), flush=True)
    print(f'Saved {figure_path}', flush=True)


def cue_window_counts(recording, units, trials, before_s, after_s, bin_size):
    """Count half-open bins in source clock time, including a bin edge at cue."""
    durations = np.asarray([before_s, after_s]) / bin_size
    if min(before_s, after_s, bin_size) <= 0 or not np.isfinite(durations).all():
        raise ValueError('Window durations and bin size must be finite and positive')
    if not np.allclose(durations, np.round(durations), rtol=0, atol=1e-8):
        raise ValueError('Both cue phases must contain an integer number of bins')
    pre_bins, post_bins = np.round(durations).astype(int)
    cues = trials.goCue_start_time.to_numpy() + float(recording.info['clock']['origin_s'])
    edges = cues[:, None] + np.arange(-pre_bins, post_bins + 1)[None] * bin_size
    supported = np.zeros(len(cues), dtype=bool)
    for start, stop in recording.intervals('pre_opto'):
        supported |= (edges[:, 0] >= start) & (edges[:, -1] <= stop)
    if not supported.all():
        raise ValueError(f'{(~supported).sum()} cue windows lack complete pre-opto support')
    if np.any(np.diff(np.sort(cues)) < before_s + after_s):
        raise ValueError('Selected cue windows overlap')
    np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].global_unit_id,
                                  units.global_unit_id)
    counts = np.empty((len(trials), len(units), pre_bins + post_bins), dtype=np.uint16)
    for column, source_row in enumerate(units.source_unit_row):
        spikes = recording.spikes(int(source_row))
        values = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
        if values.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError('Spike count overflow')
        counts[:, column] = values
        # Check phase sums independently of the 20-ms binning.
        phase_edges = cues[:, None] + np.asarray([-before_s, 0, after_s])
        direct = np.diff(np.searchsorted(spikes, phase_edges, side='left'), axis=1)
        np.testing.assert_array_equal(values[:, :pre_bins].sum(1), direct[:, 0])
        np.testing.assert_array_equal(values[:, pre_bins:].sum(1), direct[:, 1])
    return counts, pre_bins


@torch.inference_mode()
def encode_trials(model, counts, batch_size, device):
    """Return one unprojected neuron embedding per trial, without trial pooling."""
    if batch_size < 1 or counts.shape[-1] != model.time_bins:
        raise ValueError('Invalid batch size or input duration for this encoder')
    result = []
    for start in range(0, len(counts), batch_size):
        inputs = torch.as_tensor(counts[start:start + batch_size].astype(np.float32), device=device)
        result.append(model.encode(inputs).float().cpu().numpy())
    embeddings = np.concatenate(result)
    if not np.isfinite(embeddings).all() or (np.linalg.norm(embeddings, axis=-1) == 0).any():
        raise ValueError('Nonfinite or zero-length embeddings')
    # Batching must not change population context or mix neurons across trials.
    single = model.encode(torch.as_tensor(counts[:1].astype(np.float32), device=device)).cpu().numpy()
    np.testing.assert_allclose(embeddings[:1], single, atol=2e-5, rtol=2e-5)
    return embeddings


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    units, trials = pd.read_csv(source / 'units.csv'), pd.read_csv(source / 'trials.csv')
    reference = pd.read_csv(cfg.points)
    if reference.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected one point per neuron and trial')
    if not units.id.is_unique or not trials.stored_trial_index.is_unique:
        raise ValueError('Source unit and trial IDs must be unique')
    frame = reference[['condition', 'unit_id', 'stored_trial_index', 'cue_time_s']].copy()
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_allclose(frame.cue_time_s, trials.goCue_start_time.to_numpy()[ti])
    if set(frame.condition) != set(CONDITIONS):
        raise ValueError('Expected all four choice/outcome conditions')

    model, training, checkpoint = load_model(cfg.checkpoint, device=cfg.device)
    if checkpoint['epoch'] != cfg.expected_epoch:
        raise ValueError(f"Expected epoch {cfg.expected_epoch}, found {checkpoint['epoch']}")
    if not np.isclose(training['sampling']['duration'], cfg.before_s + cfg.after_s):
        raise ValueError('Extraction window must equal the trained input duration')
    cfg.checkpoint_identity = checkpoint_identity(cfg.checkpoint)
    cfg.training_epoch = int(checkpoint['epoch'])
    saved = OmegaConf.load(source.parent / 'config.yaml')
    cfg.recording = saved.recording
    cfg.source_identity = saved.source_identity
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    cache_path = cache_dir / 'cue_embeddings.npz'
    cache_config = cache_dir / 'config.yaml'
    with Recording(cfg.recording) as recording:
        if recording.identity != cfg.source_identity:
            raise ValueError('Recording identity differs from reference data')
        counts, pre_bins = cue_window_counts(recording, units, trials, float(cfg.before_s),
                                             float(cfg.after_s), float(training['sampling']['bin_size']))
    cfg.input_counts_sha256 = hashlib.sha256(counts.tobytes()).hexdigest()
    # Exact input bins and checkpoint determine whether an embedding cache is reusable.
    cache_matches = (cache_path.exists() and cache_config.exists()
                     and OmegaConf.to_container(OmegaConf.load(cache_config)) == OmegaConf.to_container(cfg))
    phase_counts = np.stack([counts[..., :pre_bins].sum(-1), counts[..., pre_bins:].sum(-1)], axis=-1)
    if cache_matches:
        with np.load(cache_path) as cached:
            np.testing.assert_array_equal(cached['unit_id'], units.id)
            np.testing.assert_array_equal(cached['stored_trial_index'], trials.stored_trial_index)
            np.testing.assert_array_equal(cached['phase_counts'], phase_counts)
            embeddings = cached['embedding']
        print('Loaded verified cue-embedding cache.', flush=True)
    else:
        print(f'Encoding {len(trials)} trials × {len(units)} neurons × {model.time_bins} bins.', flush=True)
        embeddings = encode_trials(model, counts, int(cfg.batch_size), cfg.device)
        np.savez_compressed(cache_path, embedding=embeddings, phase_counts=phase_counts,
                            unit_id=units.id.to_numpy(), stored_trial_index=trials.stored_trial_index.to_numpy())
        OmegaConf.save(cfg, cache_config)
    del model, checkpoint, counts
    if str(cfg.device).startswith('cuda'):
        torch.cuda.empty_cache()
    vectors = embeddings[ti, ui].copy()
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    frame['pre_spikes'], frame['post_spikes'] = phase_counts[ti, ui].T
    frame['cue_window_spike_count'] = frame.pre_spikes + frame.post_spikes
    # Exclude silent neuron–trial windows before fitting, without removing a
    # neuron's active trials or changing the encoder's population context.
    active = frame.cue_window_spike_count.gt(0).to_numpy()
    print(f'Excluding {(~active).sum():,} zero-spike neuron–trial windows; '
          f'retaining {active.sum():,} points.', flush=True)
    frame = frame.loc[active].reset_index(drop=True)
    vectors = vectors[active]
    frame['umap_1'], frame['umap_2'] = np.nan, np.nan
    for condition in CONDITIONS:
        selected = frame.condition.eq(condition).to_numpy()
        print(f'{condition}: fitting new UMAP for {selected.sum():,} matched points.', flush=True)
        coordinates = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist), metric='cosine',
                           random_state=int(cfg.seed), n_jobs=1).fit_transform(vectors[selected])
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite UMAP coordinates')
        frame.loc[selected, ['umap_1', 'umap_2']] = coordinates
    np.testing.assert_array_equal(frame[['condition', 'unit_id', 'stored_trial_index', 'cue_time_s']],
                                  reference.loc[active, ['condition', 'unit_id', 'stored_trial_index', 'cue_time_s']])
    assert frame.cue_window_spike_count.gt(0).all()
    coordinates_path = output / 'trial_neuron_umap_coordinates.csv'
    frame.to_csv(coordinates_path, index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_cfg = OmegaConf.create(OmegaConf.to_container(cfg))
    plot_cfg.coordinates = str(coordinates_path)
    plot_cfg.output = str(output / 'trial_neuron_umap_summary_minus0p5_to_plus3s.png')
    plot_cfg.title = 'December 10 · Regular NuCLR · 3.5-second windows · 10 epochs'
    plot_cfg.embedding_note = ('New UMAPs of −0.5 to +3 s embeddings; contrastive-only training. '
                               'Earlier neuron–trial selection, with zero-spike windows excluded before fitting.')
    OmegaConf.save(plot_cfg, output / 'plot_config.yaml')
    plot_summary(plot_cfg)
    print(frame.groupby('condition', sort=False).agg(points=('unit_id', 'size'),
          units=('unit_id', 'nunique'), trials=('stored_trial_index', 'nunique')).to_string(), flush=True)
