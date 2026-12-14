"""One shared UMAP of cached neuron–trial pairs with optional firing-rate filtering."""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from umap import UMAP

from src.common.checkpoints import checkpoint_identity
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.experiments.tuning.nuclr_cue_trial_umap import cue_window_counts


def run(cfg):
    percentile = cfg.get('exclude_rate_percentile')
    if percentile is not None and not 0 <= float(percentile) < 100:
        raise ValueError('exclude_rate_percentile must be in [0, 100), or null')
    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    cached_cfg = OmegaConf.load(source / 'cache/config.yaml')
    for field in ('checkpoint_identity', 'source_identity', 'input_counts_sha256',
                  'before_s', 'after_s', 'recording'):
        if saved[field] != cached_cfg[field]:
            raise ValueError(f'Embedding cache provenance differs: {field}')
    if checkpoint_identity(saved.checkpoint) != saved.checkpoint_identity:
        raise ValueError('Checkpoint differs from cached encoder')
    units = pd.read_csv(Path(saved.source) / 'units.csv')
    trials = pd.read_csv(Path(saved.source) / 'trials.csv')
    if not units.id.is_unique or not trials.stored_trial_index.is_unique:
        raise ValueError('Expected unique neuron and trial IDs')
    duration = float(saved.before_s + saved.after_s)
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording differs from cached source')
        _, current_units = selected_units(recording, ['CP', 'ACB'], ['sua', 'mua'])
        np.testing.assert_array_equal(units.global_unit_id, current_units.global_unit_id)
        np.testing.assert_array_equal(units.label, current_units.label)
        np.testing.assert_array_equal(units.ccf_acronym, current_units.ccf_acronym)
        current_trials, _ = audit_trials(recording)
        eligible = current_trials.loc[current_trials.usable & current_trials.animal_response.isin([0, 1])]
        np.testing.assert_array_equal(trials.stored_trial_index, eligible.stored_trial_index)
        for field in ('goCue_start_time', 'animal_response', 'rewarded'):
            np.testing.assert_allclose(trials[field], eligible[field])
        excluded_trials = len(current_trials) - len(trials)
        counts, _ = cue_window_counts(recording, units, trials, float(saved.before_s),
                                     float(saved.after_s), .02)
    if hashlib.sha256(counts.tobytes()).hexdigest() != saved.input_counts_sha256:
        raise ValueError('Current spike counts differ from cached encoder inputs')
    with np.load(source / 'cache/cue_embeddings.npz') as cache:
        np.testing.assert_array_equal(cache['unit_id'], units.id)
        np.testing.assert_array_equal(cache['stored_trial_index'], trials.stored_trial_index)
        np.testing.assert_array_equal(cache['phase_counts'].sum(-1), counts.sum(-1))
        embeddings = cache['embedding'].copy()
    if embeddings.shape != (len(trials), len(units), 128):
        raise ValueError(f'Unexpected embedding shape: {embeddings.shape}')
    vectors = embeddings.reshape(-1, embeddings.shape[-1])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError('Invalid neuron–trial embeddings')
    vectors /= norms
    ti = np.repeat(np.arange(len(trials)), len(units))
    ui = np.tile(np.arange(len(units)), len(trials))
    frame = pd.DataFrame({
        'unit_id': units.id.to_numpy()[ui],
        'stored_trial_index': trials.stored_trial_index.to_numpy()[ti],
        'region': units.ccf_acronym.to_numpy()[ui],
        'cell_type': units.label.replace({'Unlabeled': 'Untagged'}).to_numpy()[ui],
        'choice': trials.animal_response.map({0: 'Left', 1: 'Right'}).to_numpy()[ti],
        'outcome': trials.rewarded.map({0: 'Omission', 1: 'Reward'}).to_numpy()[ti],
        'recording_minute': trials.goCue_start_time.to_numpy()[ti] / 60,
        'window_rate_hz': counts.sum(-1).reshape(-1) / duration,
    })
    if frame.isna().any().any() or frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Missing metadata or duplicate neuron–trial pairs')
    del counts, embeddings
    print(f'Verified {len(units)} units × {len(trials)} trials = {len(frame):,} points; '
          f'{frame.window_rate_hz.eq(0).sum():,} silent windows retained; '
          f'{excluded_trials} invalid/no-choice trials excluded.', flush=True)
    cfg.input_points = len(frame)
    cfg.excluded_rate_points = 0
    if percentile is not None:
        cutoff = float(np.percentile(frame.window_rate_hz, float(percentile)))
        keep = frame.window_rate_hz.gt(cutoff).to_numpy()
        cfg.rate_cutoff_hz = cutoff
        cfg.excluded_rate_points = int((~keep).sum())
        frame = frame.loc[keep].reset_index(drop=True)
        vectors = vectors[keep]
        print(f'Global window-rate percentile {percentile:g} = {cutoff:g} Hz; '
              f'excluded {cfg.excluded_rate_points:,} windows at or below cutoff '
              f'(including all ties); retained {len(frame):,}.', flush=True)
    if len(frame) <= int(cfg.neighbors):
        raise ValueError('Too few retained windows for the configured UMAP neighbors')
    print('Fitting one cosine UMAP to retained neuron–trial embeddings; labels are not inputs.', flush=True)
    xy = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist), metric='cosine',
              random_state=int(cfg.seed), n_jobs=1).fit_transform(vectors)
    if xy.shape != (len(frame), 2) or not np.isfinite(xy).all():
        raise ValueError('Invalid UMAP coordinates')
    frame['umap_1'], frame['umap_2'] = xy.T
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'trial_umap_coordinates.csv', index=False)
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.source_identity = saved.source_identity
    cfg.input_counts_sha256 = saved.input_counts_sha256
    cfg.window_s = [-float(saved.before_s), float(saved.after_s)]
    cfg.selection = 'CP/ACB SUA/MUA units × audited left/right-choice trials'
    if percentile is not None:
        cfg.selection += f'; retain window rate strictly above pooled percentile {percentile:g}, including removal of cutoff ties'
    else:
        cfg.selection += '; all windows included'
    cfg.excluded_trials = excluded_trials
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_overview(frame, cfg, frame.unit_id.nunique(), frame.stored_trial_index.nunique())


def plot_overview(frame, cfg, n_units, n_trials):
    palettes = {
        'region': {'CP': '#c18c16', 'ACB': '#315b91'},
        'outcome': {'Reward': '#009e73', 'Omission': '#8b439a'},
        'choice': {'Left': '#0072b2', 'Right': '#d55e00'},
        'cell_type': {'D1': '#7b3294', 'D2': '#008837', 'Untagged': '#bdbdbd'},
    }
    panels = [('region', 'Brain region'), ('outcome', 'Reward / omission'),
              ('choice', 'Left / right choice'), ('recording_minute', 'Recording time (min)'),
              ('window_rate_hz', 'Window firing rate (Hz)'), ('cell_type', 'D1 / D2 / untagged')]
    norms = {
        'recording_minute': Normalize(0, np.ceil(frame.recording_minute.max() / 15) * 15),
        'window_rate_hz': SymLogNorm(linthresh=1, vmin=0, vmax=frame.window_rate_hz.max(), base=10),
    }
    part = frame.iloc[np.random.default_rng(int(cfg.seed)).permutation(len(frame))]
    fig, axes = plt.subplots(2, 3, figsize=tuple(cfg.figure_size), sharex=True, sharey=True)
    for ax, (field, title) in zip(axes.flat, panels):
        if field in palettes:
            palette = palettes[field]
            if not part[field].isin(palette).all():
                raise ValueError(f'Unexpected {field} values')
            ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palette),
                       s=float(cfg.point_size), linewidths=0, alpha=.8)
            ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=label)
                               for label, color in palette.items()], loc='upper center',
                      bbox_to_anchor=(.5, 1.08), ncol=len(palette), frameon=False, markerscale=1.2)
        else:
            points = ax.scatter(part.umap_1, part.umap_2, c=part[field], norm=norms[field],
                                cmap='viridis', s=float(cfg.point_size), linewidths=0, alpha=.8)
            color_axis = ax.inset_axes([0, 1.02, 1, .035])
            bar = fig.colorbar(points, cax=color_axis, orientation='horizontal')
            bar.ax.xaxis.set_ticks_position('top')
            if field == 'window_rate_hz':
                ticks = [v for v in [0, 1, 3, 10, 30, 100, 300] if v <= norms[field].vmax]
                bar.set_ticks(ticks, labels=[str(v) for v in ticks])
                bar.minorticks_off()
            else:
                bar.set_ticks(np.arange(0, norms[field].vmax + 1, 15))
        ax.set_title(title, fontsize=16, pad=50)
        ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · NuCLR · 3.5-second cue windows\n'
                 f'{len(frame):,} neuron–trial embeddings · {n_units} units · {n_trials} trials',
                 fontsize=21, y=.98)
    fig.subplots_adjust(left=.04, right=.98, top=.85, bottom=.115, wspace=.12, hspace=.30)
    start, stop = cfg.window_s
    filter_note = 'All windows included.'
    if cfg.get('exclude_rate_percentile') is not None:
        filter_note = (f'Window rate > pooled P{cfg.exclude_rate_percentile:g} ({cfg.rate_cutoff_hz:g} Hz); '
                       f'{cfg.excluded_rate_points:,} windows removed, including cutoff ties.')
    fig.text(.04, .035,
             f'One point = one neuron on one trial, {start:g} to +{stop:g} s around the cue. One shared UMAP; no trial averaging.\n'
             f'CP/ACB SUA + MUA. {filter_note} {cfg.excluded_trials} invalid/no-choice trials excluded.\n'
             f'Firing rate = window spike count / {stop - start:g} s; colors linear from 0–1 Hz, logarithmic above 1 Hz. Time is relative to recording start.',
             fontsize=11, linespacing=1.5)
    path = Path(cfg.output) / 'trial_umap_overview.png'
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)
