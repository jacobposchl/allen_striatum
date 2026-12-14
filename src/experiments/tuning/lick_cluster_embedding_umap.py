"""Condition-averaged learned neuron geometry with external timing labels."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import umap

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def plot_mean_lag(cfg):
    """Recolor saved coordinates by the signed mean of eligible local peak lags."""
    output, timing = Path(cfg.output), Path(cfg.timing_source)
    frame = pd.read_csv(output / 'neuron_umap_coordinates.csv')
    units = pd.read_csv(timing / 'units.csv')
    with np.load(timing / 'cache/profiles.npz') as cache:
        lag = cache['lag']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    norm = SymLogNorm(linthresh=.05, vmin=-1, vmax=1, base=10)
    for c, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        part = frame.loc[frame.condition.eq(condition)]
        ids = part.unit_index.to_numpy()
        np.testing.assert_array_equal(units.iloc[ids].id.to_numpy(), part.unit_id.to_numpy())
        values = np.nanmean(lag[c, ids], axis=1)
        assert np.isfinite(values).all()
        frame.loc[part.index, 'mean_peak_lag_s'] = values
        frame.loc[part.index, 'valid_lag_windows'] = np.isfinite(lag[c, ids]).sum(axis=1)
        im = ax.scatter(part.umap_1, part.umap_2, c=values, cmap='RdBu_r', norm=norm,
                        s=28, linewidths=.25, edgecolors='white')
        ax.set(title=f'{condition.replace("_", " · ").upper()}\n{len(part)} units',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Learned neuron embeddings · session-averaged peak lick lag', fontsize=16)
    fig.tight_layout(rect=(0, .10, .88, .94))
    cax = fig.add_axes([.9, .25, .018, .5])
    ticks = [-1, -.5, -.2, -.1, -.05, 0, .05, .1, .2, .5, 1]
    bar = fig.colorbar(im, cax=cax, ticks=ticks, label='Mean peak lag (s) · symmetric log colors')
    bar.ax.set_yticklabels([f'{x:g}' for x in ticks])
    fig.text(.07, .025, 'Same learned-embedding UMAP coordinates and units; no refitting. Blue = neural lead; red = neural follow.\n'
             'Color: signed arithmetic mean of valid 5-min-window peak lags, separately by trial condition (equal window weights).\n'
             'Opposite-sign lags can cancel. Missing/weak windows omitted; existing median |lag| >20 ms row filter retained.', fontsize=9)
    fig.savefig(output / 'learned_neuron_umap_by_mean_peak_lag.png', dpi=180)
    plt.close(fig)
    frame.to_csv(output / 'neuron_umap_mean_peak_lag.csv', index=False)
    print('Recolored saved UMAP coordinates by mean peak lag.')


def run(cfg):
    source, timing, output = Path(cfg.source), Path(cfg.timing_source), Path(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    timing_units = pd.read_csv(timing / 'units.csv')
    trials = pd.read_csv(source / 'trials.csv')
    membership = pd.read_csv(timing / 'cluster_membership.csv')
    with np.load(source / 'cache/trained_full.npz') as cache:
        embedding = cache['embedding'].astype(np.float32)
        np.testing.assert_array_equal(cache['unit_indices'], np.arange(len(units)))
    with np.load(timing / 'cache/profiles.npz') as cache:
        lag = cache['lag']
    if units.global_unit_id.duplicated().any() or timing_units.global_unit_id.duplicated().any():
        raise ValueError('Unit identifiers must be unique')
    lookup = pd.Series(np.arange(len(units)), index=units.global_unit_id)
    model_rows = lookup.loc[timing_units.global_unit_id].to_numpy()
    np.testing.assert_array_equal(units.iloc[model_rows].id, timing_units.id)
    assert embedding.shape == (len(trials), 2, len(units), 128)
    assert trials.usable.all()
    norms = np.linalg.norm(embedding, axis=-1, keepdims=True)
    if not np.isfinite(embedding).all() or np.any(norms == 0):
        raise ValueError('Invalid learned embedding vectors')
    # Equal weight per trial and per cue phase; cosine geometry of learned features.
    embedding /= norms
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    colors = plt.get_cmap('tab10')
    frames, means = [], {}
    for c, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        side = 0 if condition.startswith('left') else 1
        rewarded = int(condition.endswith('_reward'))
        selected_trials = trials.animal_response.eq(side) & trials.rewarded.eq(rewarded)
        part = membership.loc[membership.condition.eq(condition) & membership.cluster.gt(0)].copy()
        typical_lag = np.nanmedian(np.abs(lag[c, part.unit_index.to_numpy()]), axis=1)
        part = part.loc[typical_lag > cfg.minimum_median_abs_lag_s].copy()
        rows = model_rows[part.unit_index.to_numpy()]
        vectors = embedding[selected_trials.to_numpy()].mean(axis=(0, 1))[rows]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        assert np.isfinite(vectors).all() and len(part) > cfg.neighbors
        coordinates = umap.UMAP(n_neighbors=cfg.neighbors, min_dist=cfg.min_dist,
                                metric='cosine', random_state=cfg.seed, n_jobs=1).fit_transform(vectors)
        assert coordinates.shape == (len(part), 2) and np.isfinite(coordinates).all()
        part['umap_1'], part['umap_2'] = coordinates.T
        part['trials_averaged'] = int(selected_trials.sum())
        frames.append(part)
        means[condition] = vectors
        means[condition + '_unit_id'] = part.unit_id.to_numpy()
        for cluster in sorted(part.cluster.unique()):
            mask = part.cluster.eq(cluster).to_numpy()
            ax.scatter(*coordinates[mask].T, s=25, alpha=.8, color=colors((cluster-1) % 10),
                       linewidths=.25, edgecolors='white', label=f'C{cluster} · n={mask.sum()}')
        ax.set(title=f'{condition.replace("_", " · ").upper()}\n{len(part)} units · {selected_trials.sum()} trials',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.legend(frameon=False, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        print(f'{condition}: {len(part)} neuron embeddings; {selected_trials.sum()} trials', flush=True)
    fig.suptitle('Learned neuron embeddings colored by lick-timing cluster', fontsize=17)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.text(.08, .025, 'One point per unit. Mean normalized 128D forecasting embeddings across trials and both cue phases (−1 to 0, 0 to +1 s).\n'
             'Separate cosine UMAP fits; cluster labels used only for coloring. Axes and cluster numbers are condition-specific.\n'
             '5-min timing clusters; median |lag| >20 ms filter. These cue-window embeddings do not summarize the full trial.', fontsize=9)
    fig.savefig(output / 'learned_neuron_umap_by_timing_cluster.png', dpi=180)
    plt.close(fig)
    pd.concat(frames, ignore_index=True).to_csv(output / 'neuron_umap_coordinates.csv', index=False)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/condition_mean_embeddings.npz', **means)
    OmegaConf.save(cfg, output / 'config.yaml')
