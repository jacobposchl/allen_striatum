"""Project original-space condition and outcome means into a fixed neuron UMAP."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


CONDITIONS = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
LABELS = ('LR', 'RR', 'LO', 'RO')
COLORS = ('#d64d93', '#7752b8', '#e88b24', '#159c79')


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    indices = np.flatnonzero(units.id.eq(int(cfg.unit_id)))
    if len(indices) != 1:
        raise ValueError(f'Expected one unit with ID {cfg.unit_id}, found {len(indices)}.')
    neuron = int(indices[0])
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    values = joint[:, neuron]
    masks = [trials.condition.eq(condition).to_numpy() for condition in CONDITIONS]
    if not all(mask.any() for mask in masks) or not np.isfinite(values).all():
        raise ValueError('Need finite joint embeddings and trials in all four conditions.')
    means = np.stack([values[mask].mean(0) for mask in masks])
    # Average in the original decoder representation, before nonlinear projection.
    outcomes = np.stack([.5 * (means[0] + means[1]), .5 * (means[2] + means[3])])
    np.testing.assert_allclose(outcomes[0] - outcomes[1],
                               .5 * (means[0] + means[1] - means[2] - means[3]), atol=2e-6)
    reducer = UMAP(n_components=2, n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist),
                   metric='euclidean', random_state=int(cfg.seed), transform_seed=int(cfg.seed), n_jobs=1)
    print(f'Unit {cfg.unit_id}: fitting UMAP to {len(values)} trials × {values.shape[1]} dimensions.', flush=True)
    coordinates = reducer.fit_transform(values)
    projected_means = reducer.transform(np.concatenate([means, outcomes]))
    if not np.isfinite(projected_means).all():
        raise ValueError('UMAP mean projections contain nonfinite values.')

    records = trials[['stored_trial_index', 'condition', 'split']].copy()
    records['kind'] = 'trial'
    records['UMAP_1'], records['UMAP_2'] = coordinates.T
    summary = pd.DataFrame({'kind': ['condition_mean'] * 4 + ['balanced_outcome_mean'] * 2,
                            'condition': list(CONDITIONS) + ['reward', 'omission'],
                            'UMAP_1': projected_means[:, 0], 'UMAP_2': projected_means[:, 1]})
    pd.concat([records, summary], ignore_index=True).to_csv(
        output / f'unit_{cfg.unit_id}_coordinates.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.045, right=.985, bottom=.12, top=.86, wspace=.15)
    for mask, label, color in zip(masks, LABELS, COLORS):
        axes[0].scatter(*coordinates[mask].T, s=20, color=color, alpha=.8,
                        edgecolors='none', label=label)
    for point, color in zip(projected_means[:4], COLORS):
        axes[1].scatter(*point, s=125, color=color, edgecolors='white', linewidths=1, zorder=3)
    reward, omission = projected_means[4:]
    axes[2].annotate('', xy=reward, xytext=omission,
                     arrowprops=dict(arrowstyle='-|>', mutation_scale=21, lw=2, color='#424242',
                                     shrinkA=9, shrinkB=9), zorder=2)
    for point, label, color in [(reward, 'Reward', '#267cb8'), (omission, 'Omission', '#dd8931')]:
        axes[2].scatter(*point, s=155, color=color, edgecolors='white', linewidths=1, zorder=3)
        axes[2].annotate(label, point, xytext=(10, 10), textcoords='offset points', fontsize=12)
    all_coordinates = np.concatenate([coordinates, projected_means])
    lower, upper = all_coordinates.min(0), all_coordinates.max(0)
    margin = (upper - lower) * .24
    for ax, title in zip(axes, ['Each dot = one trial', 'Mean within each trial category',
                                'Choice-balanced outcome means']):
        ax.set_title(title, fontsize=13, pad=15)
        ax.set(xlabel='UMAP 1', xlim=(lower[0] - margin[0], upper[0] + margin[0]),
               ylim=(lower[1] - margin[1], upper[1] + margin[1]))
        ax.set_aspect('equal', adjustable='box')
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel('UMAP 2')
    axes[0].legend(loc='upper left', ncol=2, frameon=True, facecolor='white',
                   edgecolor='#dddddd', framealpha=.95, fontsize=9, markerscale=1.4,
                   borderpad=.4, handletextpad=.3, columnspacing=.7)
    path = output / f'unit_{cfg.unit_id}_outcome_averaging.png'
    fig.savefig(path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(path.resolve(), flush=True)
