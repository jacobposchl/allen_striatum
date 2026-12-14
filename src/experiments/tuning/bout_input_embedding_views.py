"""Trial-level UMAP/PCA views of event-informed NuCLR with behavioral annotations."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from umap import UMAP

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.bout_events import LickBoutEvents
from src.data.intervals import intersect
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from .pooled_bout_peak_timing import pool_peak_times


@torch.inference_mode()
def extract_trial_cache(cfg, session, model, training, output):
    """Encode and save every eligible neuron–trial window without fitting a visualization."""
    duration = float(training['sampling']['duration'])
    dt = float(training['sampling']['bin_size'])
    if not np.isclose(duration, cfg.before_s + cfg.after_s):
        raise ValueError('Cue window duration must match the trained model')
    with Recording(session.recording) as recording:
        origin = float(recording.info['origin_s'])
        _, units = selected_units(recording, list(cfg.regions), ['sua', 'mua'])
        trials, _ = audit_trials(recording)
        trials = trials.loc[trials.usable & trials.animal_response.isin([0, 1])].copy()
        bout_events = LickBoutEvents(recording, float(training['data']['bout_gap_s']))
        bounds = intersect(recording.intervals(training['data']['domain'], training['data']['buffer_s']),
                           bout_events.eligible_intervals)
        starts = trials.goCue_start_time.to_numpy() + origin - cfg.before_s
        valid = np.zeros(len(starts), bool)
        for low, high in bounds:
            valid |= (starts >= low) & (starts + duration <= high)
        trials = trials.loc[valid].reset_index(drop=True)
        starts = starts[valid]
        if trials.empty or units.empty:
            raise ValueError(f'No eligible neuron/trial population for {session.name}')
        edges = starts[:, None] + np.arange(model.time_bins + 1) * dt
        counts = np.empty((len(trials), len(units), model.time_bins), np.float32)
        for column, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row))
            counts[:, column] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
        channels = np.stack([bout_events.window(start, duration, dt) for start in starts])
        print(f'{session.label}: encoding {len(trials)} trials × {len(units)} CP/ACB units.', flush=True)
        vectors = []
        for first in range(0, len(trials), cfg.batch_size):
            spike_tensor = torch.as_tensor(counts[first:first+cfg.batch_size], device=cfg.device)
            event_tensor = torch.as_tensor(channels[first:first+cfg.batch_size], device=cfg.device)
            vectors.append(model.encode(spike_tensor, bout_events=event_tensor).float().cpu().numpy())
        embedding = np.concatenate(vectors)
        source_identity = recording.identity
    if not np.isfinite(embedding).all():
        raise ValueError('Nonfinite embeddings')
    pre_bins = round(cfg.before_s / dt)
    phase_counts = np.stack([counts[..., :pre_bins].sum(-1), counts[..., pre_bins:].sum(-1)], axis=-1)
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache/'cue_embeddings.npz', embedding=embedding, phase_counts=phase_counts,
                        unit_ids=units.id.to_numpy(), trial_index=trials.stored_trial_index.to_numpy(),
                        bout_events=channels)
    units.to_csv(output/'units.csv', index=False)
    trials.to_csv(output/'trials.csv', index=False)
    return embedding, phase_counts, units, trials, source_identity


def extract(cfg, session, model, training, output):
    embedding, phase_counts, units, trials, source_identity = extract_trial_cache(cfg, session, model, training, output)
    duration = float(training['sampling']['duration'])

    peak_source = Path(session.peak_source)
    peak_trials = pd.read_csv(peak_source/'trials.csv')
    with np.load(peak_source/'cache/peak_timing.npz') as cache:
        np.testing.assert_array_equal(cache['unit_ids'], units.id)
        peaks, _, _ = pool_peak_times(cache['trial_rate_hz'], cache['offsets_s'], 5, 3)
        event_names = cache['event_types']
    trial_rows, unit_rows = np.where(phase_counts.sum(-1) > 0)
    selected_trials = trials.iloc[trial_rows]
    condition = np.char.add(np.where(selected_trials.animal_response.eq(0), 'Left · ', 'Right · '),
                           np.where(selected_trials.rewarded.eq(1), 'Reward', 'Omission'))
    total = phase_counts[trial_rows, unit_rows].sum(-1)
    frame = pd.DataFrame(dict(unit_id=units.id.to_numpy()[unit_rows],
        trial_index=selected_trials.stored_trial_index.to_numpy(), condition=condition,
        region=units.ccf_acronym.to_numpy()[unit_rows], cell_label=units.label.to_numpy()[unit_rows],
        recording_minute=selected_trials.goCue_start_time.to_numpy()/60, firing_rate=total/duration,
        post_fraction=phase_counts[trial_rows, unit_rows, 1]/total))
    matched = pd.Index(peak_trials.trial_index).get_indexer(frame.trial_index)
    for index, event in enumerate(event_names):
        values = np.full(len(frame), np.nan)
        present = matched >= 0
        values[present] = peaks[unit_rows[present], matched[present], index]
        frame[f'{event}_peak_s'] = values
    vectors = embedding[trial_rows, unit_rows]
    available_points = len(frame)
    if len(frame) > cfg.maximum_points:
        keep = np.sort(np.random.default_rng(cfg.seed).choice(len(frame), cfg.maximum_points, replace=False))
        frame, vectors = frame.iloc[keep].reset_index(drop=True), vectors[keep]
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError('Zero-length embedding')
    vectors = vectors / norm
    return frame, vectors, dict(source_identity=source_identity, eligible_trials=len(trials),
                                population_units=len(units), available_points=available_points,
                                plotted_points=len(frame))


def draw(frame, session, output, kind, variance, metadata, cfg, *, pooling=None, color_limits=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LogNorm
    from matplotlib.lines import Line2D

    palettes = {
        'region': {'CP': '#c99419', 'ACB': '#334b62'},
        'cell_label': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'},
        'condition': {'Left · Reward': '#0072b2', 'Right · Reward': '#d55e00',
                      'Left · Omission': '#56b4e9', 'Right · Omission': '#cc79a7'},
    }
    fields = [('region', 'Anatomical region'), ('cell_label', 'Recorded cell label'),
              ('condition', 'Choice and outcome'), ('recording_minute', 'Recording time (min)'),
              ('firing_rate', 'Window firing rate (Hz)'), ('post_fraction', 'Fraction of spikes after cue'),
              ('onset_peak_s', 'Peak relative to bout onset (s)'), ('offset_peak_s', 'Peak relative to bout offset (s)')]
    point_size = 2
    if pooling is not None:
        point_size = 15 if pooling == 'condition' else 35
        fields[3] = ('recording_minute', 'Mean contributing trial time (min)')
        fields[4] = ('firing_rate', 'Mean active-window firing rate (Hz)')
        if pooling == 'session':
            palettes['condition'] = {'All trials': '#737373'}
    norms = {'recording_minute': Normalize(frame.recording_minute.min(), frame.recording_minute.max()),
             'firing_rate': LogNorm(frame.firing_rate.min(), frame.firing_rate.max()),
             'post_fraction': Normalize(0, 1), 'onset_peak_s': Normalize(-.5, .5), 'offset_peak_s': Normalize(-.5, .5)}
    if color_limits is not None:
        for field, (vmin, vmax) in color_limits.items():
            norms[field].vmin, norms[field].vmax = vmin, vmax
    columns = ['umap_1', 'umap_2'] if kind == 'UMAP' else ['pc1', 'pc2']
    part = frame.sample(frac=1, random_state=cfg.seed)
    xy = part[columns].to_numpy()
    low, high = xy.min(0), xy.max(0)
    padding = (high-low)*.04
    fig = plt.figure(figsize=(24, 13))
    grid = fig.add_gridspec(2, 4, left=.045, right=.985, bottom=.12, top=.88, wspace=.22, hspace=.32)
    for cell, (field, title) in zip(grid, fields):
        inner = cell.subgridspec(2, 1, height_ratios=[.12, 1], hspace=.17)
        header, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        header.set_title(title, fontsize=15, pad=13)
        if field in palettes:
            header.axis('off')
            palette = palettes[field]
            if not part[field].isin(palette).all():
                raise ValueError(f'Unexpected {field} values: {part[field].unique()}')
            ax.scatter(*xy.T, c=part[field].map(palette), s=point_size,
                       alpha=.75 if pooling is None else .85, linewidths=0)
            header.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=label)
                                   for label, color in palette.items()], loc='center', frameon=False,
                          ncol=2 if field=='condition' else len(palette), fontsize=10)
        else:
            cmap = matplotlib.colormaps['RdBu_r' if field.endswith('_peak_s') else 'viridis'].copy()
            cmap.set_bad('#c9c9c9')
            image = ax.scatter(*xy.T, c=part[field], cmap=cmap, norm=norms[field],
                               s=point_size, linewidths=0, plotnonfinite=True)
            bar = fig.colorbar(image, cax=header, orientation='horizontal')
            bar.ax.tick_params(labelsize=10)
            if field.endswith('_peak_s'):
                bar.set_ticks([-.5, 0, .5])
                ax.text(.02, .02, f'{part[field].notna().mean():.0%} defined', transform=ax.transAxes, fontsize=10)
        ax.set(xlim=(low[0]-padding[0], high[0]+padding[0]), ylim=(low[1]-padding[1], high[1]+padding[1]),
               xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
        if kind == 'PCA':
            ax.set_xlabel(f'PC1 · {variance[0]:.1%} variance', fontsize=10)
            ax.set_ylabel(f'PC2 · {variance[1]:.1%} variance', fontsize=10)
    if pooling is None:
        title = f'{session.label} · NuCLR with onset/offset inputs · {kind}'
        subtitle = f'{metadata["population_units"]} CP/ACB units · {metadata["eligible_trials"]} trials · ' \
                   f'{len(frame):,} neuron–trial points · All trial types pooled'
        footer = 'One point = one neuron on one trial; cue window −0.5 to +3 s. Same coordinates in every panel.\n' \
                 f'Random subset of {metadata["available_points"]:,} nonzero-spike windows; no embedding averaging. ' \
                 'Peak colors use rolling 5-trial pooled firing curves; gray = unavailable peak.\n' \
                 'Training-session visualization; behavior was supplied to the encoder. PCA/UMAP fitted separately per session.'
        path = output/f'{kind.lower()}_trial_embeddings.png'
    else:
        description = 'Pooled by choice × outcome' if pooling == 'condition' else 'Pooled across the session'
        point = 'neuron × choice/outcome' if pooling == 'condition' else 'neuron'
        title = f'{session.label} · {description} · UMAP'
        subtitle = f'NuCLR with onset/offset inputs · {frame.unit_id.nunique()} of {metadata["population_units"]} CP/ACB units · ' \
                   f'{metadata["eligible_trials"]} trials · {len(frame):,} points'
        footer = f'One point = one {point}; mean of normalized active-trial embeddings, renormalized. Cue window −0.5 to +3 s.\n' \
                 'Peak colors = peaks of pooled bout-aligned firing curves (±0.5 s); gray = unavailable. Same color scales as the trial-level figure.\n' \
                 'All cached active windows included. Training-session visualization; behavior supplied to the encoder. Separate UMAP fit for each pooling level.'
        path = output/f'umap_pooled_{pooling}.png'
    fig.suptitle(title, fontsize=25, y=.978)
    fig.text(.5, .94, subtitle, ha='center', fontsize=15)
    fig.text(.045, .045, footer, fontsize=11, linespacing=1.6)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(path, flush=True)


def run(cfg):
    torch.set_num_threads(int(cfg.cpu_threads))
    model, training, saved = load_model(cfg.checkpoint, device=cfg.device)
    if not model.use_bout_events:
        raise ValueError('Expected a checkpoint trained with bout inputs')
    identity = checkpoint_identity(cfg.checkpoint)
    for session in cfg.sessions:
        output = Path(cfg.output)/session.name
        output.mkdir(parents=True, exist_ok=True)
        frame, vectors, metadata = extract(cfg, session, model, training, output)
        print(f'{session.label}: PCA and UMAP on {len(frame):,} points.', flush=True)
        pca = PCA(n_components=10, svd_solver='randomized', random_state=cfg.seed)
        coordinates = pca.fit_transform(vectors)
        frame['pc1'], frame['pc2'] = coordinates[:, :2].T
        mapper = UMAP(n_neighbors=cfg.neighbors, min_dist=cfg.min_dist, metric='cosine',
                      random_state=cfg.seed, n_jobs=1, n_epochs=cfg.umap_epochs)
        coordinates = mapper.fit_transform(vectors)
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite UMAP coordinates')
        frame['umap_1'], frame['umap_2'] = coordinates.T
        frame.to_csv(output/'coordinates.csv', index=False)
        pd.DataFrame(dict(component=np.arange(1, 11), explained_variance=pca.explained_variance_ratio_)).to_csv(
            output/'pca_variance.csv', index=False)
        OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), **metadata,
                                        **identity, 'training_epoch': int(saved['epoch'])}), output/'config.yaml')
        for kind in ['UMAP', 'PCA']:
            draw(frame, session, output, kind, pca.explained_variance_ratio_, metadata, cfg)
