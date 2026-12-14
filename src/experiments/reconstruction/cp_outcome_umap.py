"""Unsupervised CP-only projection of condition-balanced outcome contrasts."""
from pathlib import Path
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def plot_component_pairs(frame, output, cfg):
    pairs = list(combinations(range(1, 7), 2))
    colors = {'Unlabeled': '#bdbdbd', 'D1': '#8638a6', 'D2': '#138a4c'}
    # All panels are projections of one six-dimensional fit, never separate 2D fits.
    for page, start in enumerate(range(0, len(pairs), 5), 1):
        fig, axes = plt.subplots(2, 3, figsize=(12, 8.5), layout='constrained')
        for ax, (first, second) in zip(axes.flat, pairs[start:start + 5]):
            for label, color in colors.items():
                subset = frame[frame.cell_type.eq(label)]
                ax.scatter(subset[f'umap_{first}'], subset[f'umap_{second}'], c=color,
                    s=21 if label == 'Unlabeled' else 37,
                    alpha=.55 if label == 'Unlabeled' else .95,
                    edgecolors='white', linewidths=.3, label=f'{label} (n={len(subset)})')
            ax.set(xlabel=f'UMAP {first}', ylabel=f'UMAP {second}', xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
        legend_ax = axes.flat[-1]
        legend_ax.set_axis_off()
        handles, labels = axes.flat[0].get_legend_handles_labels()
        legend_ax.legend([handles[i] for i in [1, 2, 0]], [labels[i] for i in [1, 2, 0]],
                         loc='center', frameon=False, fontsize=13)
        fig.suptitle(f'December 10 · CP reward − omission embeddings\n'
                     f'6D UMAP · 1 dot = 1 neuron · Component pairs {start + 1}–{start + 5} of 15', fontsize=16)
        path = output / f'cp_outcome_umap_6d_pairs_{page}.png'
        fig.savefig(path, dpi=int(cfg.dpi))
        plt.close(fig)
        print(path.resolve(), flush=True)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    means = [joint[trials.condition.eq(c).to_numpy()].astype(float).mean(0) for c in conditions]
    contrast = .5 * (means[0] + means[1] - means[2] - means[3])
    # Verify the labeled subset matches the feature used for the decoding result.
    reference = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    indices = units.set_index('id').index.get_indexer(reference.id)
    if (indices < 0).any():
        raise ValueError('Reference decoder contains missing unit IDs.')
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        np.testing.assert_allclose(contrast[indices], saved['joint_contrasts'][:, 256:512], atol=2e-5, rtol=2e-5)
    cp = units.ccf_acronym.eq('CP').to_numpy()
    frame = units.loc[cp, ['id', 'label', 'ccf_acronym']].reset_index(drop=True)
    features = StandardScaler().fit_transform(contrast[cp])
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite contrast features.')
    components = int(cfg.get('components', 2))
    if components not in [2, 6]:
        raise ValueError('This figure supports the original 2D view or all pairs of a 6D UMAP.')
    coordinates = UMAP(n_components=components, n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist),
        metric='euclidean', random_state=int(cfg.seed), n_jobs=1).fit_transform(features)
    frame['cell_type'] = frame.label.where(frame.label.isin(['D1', 'D2']), 'Unlabeled')
    if coordinates.shape != (len(frame), components) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates.')
    frame[[f'umap_{i + 1}' for i in range(components)]] = coordinates
    frame.to_csv(output / 'cp_neuron_coordinates.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    if components == 6:
        plot_component_pairs(frame, output, cfg)
        print(frame.cell_type.value_counts().to_string())
        print('15 unique coordinate pairs from one label-free 6D fit; contrast features verified against decoder cache.')
        return
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    for label, color in [('Unlabeled', '#bdbdbd'), ('D1', '#8638a6'), ('D2', '#138a4c')]:
        subset = frame[frame.cell_type.eq(label)]
        ax.scatter(subset.umap_1, subset.umap_2, c=color,
            s=35 if label == 'Unlabeled' else 60, alpha=.75 if label == 'Unlabeled' else .95,
            edgecolors='white', linewidths=.4, label=f'{label} (n={len(subset)})')
    ax.set_title('December 10 · CP neurons\nReward − omission joint representation · 1 dot = 1 neuron', fontsize=14)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in [1, 2, 0]], [labels[i] for i in [1, 2, 0]], frameon=False)
    fig.savefig(output / 'cp_outcome_umap.png', dpi=int(cfg.dpi))
    plt.close(fig)
    print(frame.cell_type.value_counts().to_string())
    print(f'Features verified against decoding cache; saved {output / "cp_outcome_umap.png"}')
