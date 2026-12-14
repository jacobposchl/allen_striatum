"""Compare matched cue-window UMAPs before and after anchor weighting."""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch
from umap import UMAP

from src.common.checkpoints import checkpoint_identity, load_model
from src.data.recording import Recording
from src.experiments.tuning.nuclr_cue_trial_umap import cue_window_counts, encode_trials


def run(baseline_source, weighted_checkpoint, output, device='cuda'):
    baseline_source, output = Path(baseline_source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    source_cfg = OmegaConf.load(baseline_source / 'config.yaml')
    joint = baseline_source / 'joint_conditions'
    umap_cfg = OmegaConf.load(joint / 'config.yaml')
    if source_cfg.checkpoint_identity != umap_cfg.checkpoint_identity:
        raise ValueError('Baseline UMAP and embedding checkpoints differ')
    if checkpoint_identity(source_cfg.checkpoint) != source_cfg.checkpoint_identity:
        raise ValueError('Baseline checkpoint differs from saved provenance')
    torch.set_num_threads(int(source_cfg.cpu_threads))
    frame = pd.read_csv(joint / 'trial_condition_umap_coordinates.csv')
    units = pd.read_csv(Path(source_cfg.source) / 'units.csv')
    trials = pd.read_csv(Path(source_cfg.source) / 'trials.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Expected unique neuron–trial points')
    ui = pd.Series(np.arange(len(units)), index=units.id).loc[frame.unit_id].to_numpy()
    ti = pd.Series(np.arange(len(trials)), index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_allclose(frame.cue_time_s, trials.goCue_start_time.to_numpy()[ti])
    model, training, checkpoint = load_model(weighted_checkpoint, device=device)
    duration = float(source_cfg.before_s + source_cfg.after_s)
    if checkpoint['epoch'] != source_cfg.expected_epoch or not np.isclose(training['sampling']['duration'], duration):
        raise ValueError('Weighted checkpoint epoch or input duration differs from baseline')
    with Recording(source_cfg.recording) as recording:
        if recording.identity != source_cfg.source_identity:
            raise ValueError('Recording differs from baseline data')
        counts, pre_bins = cue_window_counts(recording, units, trials, float(source_cfg.before_s),
                                             float(source_cfg.after_s), float(training['sampling']['bin_size']))
    digest = hashlib.sha256(counts.tobytes()).hexdigest()
    if digest != source_cfg.input_counts_sha256 or digest != umap_cfg.input_counts_sha256:
        raise ValueError('Input spike counts differ from baseline')
    phase_counts = np.stack([counts[..., :pre_bins].sum(-1), counts[..., pre_bins:].sum(-1)], axis=-1)
    np.testing.assert_array_equal(frame[['pre_spikes', 'post_spikes']], phase_counts[ti, ui])
    np.testing.assert_array_equal(frame.cue_window_spike_count, phase_counts[ti, ui].sum(-1))
    if not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Expected the original nonzero-spike point selection')
    identity = checkpoint_identity(weighted_checkpoint)
    cache_path = cache_dir / 'weighted_cue_embeddings.npz'
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if str(cached['encoder_signature']) != identity['encoder_signature'] or str(cached['input_counts_sha256']) != digest:
                raise ValueError('Embedding cache differs from requested checkpoint or data')
            np.testing.assert_array_equal(cached['unit_id'], units.id)
            np.testing.assert_array_equal(cached['stored_trial_index'], trials.stored_trial_index)
            embeddings = cached['embedding']
        print('Loaded verified weighted cue embeddings.', flush=True)
    else:
        print(f'Encoding {len(trials)} trials × {len(units)} neurons for the weighted model.', flush=True)
        embeddings = encode_trials(model, counts, int(source_cfg.batch_size), device)
        np.savez_compressed(cache_path, embedding=embeddings, unit_id=units.id.to_numpy(),
                            stored_trial_index=trials.stored_trial_index.to_numpy(),
                            encoder_signature=identity['encoder_signature'], input_counts_sha256=digest)
    del model, checkpoint, counts
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    vectors = embeddings[ti, ui].copy()
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(vectors).all() or (lengths == 0).any():
        raise ValueError('Invalid embeddings')
    vectors /= lengths
    config = OmegaConf.create(dict(
        baseline_source=str(baseline_source), baseline_checkpoint=OmegaConf.to_container(source_cfg.checkpoint_identity),
        weighted_checkpoint=identity, input_counts_sha256=digest, recording=source_cfg.recording,
        source_identity=source_cfg.source_identity, window_s=[-float(source_cfg.before_s), float(source_cfg.after_s)],
        neighbors=int(umap_cfg.neighbors), min_dist=float(umap_cfg.min_dist), seed=int(umap_cfg.seed),
        metric='cosine', point_count=len(frame),
        point_selection='Original joint UMAP neuron–trial points; zero-spike windows excluded; no trial averaging',
        color='Window spike count / 3.5 seconds; shared logarithmic scale',
        layout='Independent UMAP fits; baseline coordinates reused without alteration'))
    coordinate_path = output / 'matched_trial_umap_coordinates.csv'
    if coordinate_path.exists():
        if OmegaConf.load(output / 'config.yaml') != config:
            raise ValueError('Saved UMAP differs from requested settings')
        cached = pd.read_csv(coordinate_path)
        pd.testing.assert_frame_equal(cached[['unit_id', 'stored_trial_index']], frame[['unit_id', 'stored_trial_index']])
        weighted_xy = cached[['weighted_umap_1', 'weighted_umap_2']].to_numpy()
    else:
        print(f'Fitting weighted UMAP to {len(frame):,} matched neuron–trial points.', flush=True)
        weighted_xy = UMAP(n_neighbors=config.neighbors, min_dist=config.min_dist, metric=config.metric,
                           random_state=config.seed, n_jobs=1).fit_transform(vectors)
    if weighted_xy.shape != (len(frame), 2) or not np.isfinite(weighted_xy).all():
        raise ValueError('Invalid UMAP coordinates')
    frame = frame.rename(columns={'umap_1': 'baseline_umap_1', 'umap_2': 'baseline_umap_2'})
    frame['weighted_umap_1'], frame['weighted_umap_2'] = weighted_xy.T
    frame['window_rate_hz'] = frame.cue_window_spike_count / duration
    frame.to_csv(coordinate_path, index=False)
    OmegaConf.save(config, output / 'config.yaml')
    plot(frame, output, config.seed)


def plot(frame, output, seed):
    norm = LogNorm(frame.window_rate_hz.min(), frame.window_rate_hz.max())
    order = np.random.default_rng(seed).permutation(len(frame))
    part = frame.iloc[order]
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    for ax, model, title in zip(axes, ['baseline', 'weighted'],
                                ['Original NuCLR', 'NuCLR · 2× weight for low-rate anchors']):
        x, y = part[f'{model}_umap_1'], part[f'{model}_umap_2']
        ax.scatter(x, y, c=part.window_rate_hz, cmap='viridis', norm=norm, s=3, linewidths=0)
        ax.set(title=title, xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.title.set_fontsize(18)
        ax.set_aspect('equal', adjustable='box')
        ax.spines[['top', 'right']].set_visible(False)
    fig.subplots_adjust(left=.045, right=.91, bottom=.17, top=.84, wspace=.12)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='viridis'),
                       cax=fig.add_axes([.935, .28, .015, .43]))
    ticks = [v for v in [.3, 1, 3, 10, 30, 100, 300] if norm.vmin <= v <= norm.vmax]
    bar.set_ticks(ticks, labels=[f'{v:g}' for v in ticks])
    bar.minorticks_off()
    bar.set_label('Cue-window firing rate (Hz; log scale)', fontsize=12, labelpad=10)
    fig.suptitle('December 10 · Firing rate in matched neuron–trial UMAPs', fontsize=23, y=.96)
    fig.text(.5, .905, f'{len(frame):,} identical points per model · All four choice/outcome conditions · 10 epochs',
             ha='center', fontsize=15)
    fig.text(.045, .08,
             'One point = one neuron on one trial; −0.5 to +3 s around cue. Zero-spike windows excluded; no trial averaging.\n'
             'Shared firing-rate colors and drawing order. Independent UMAP fits with identical settings; positions and orientations are not aligned.\n'
             'Training weights use recording-wide firing rate <1 Hz; colors show firing rate within each trial window.',
             fontsize=11, linespacing=1.6)
    path = output / 'firing_rate_umap_comparison.png'
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)

