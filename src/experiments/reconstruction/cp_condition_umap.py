"""Shared UMAP of neuron-by-condition mean decoder representations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
COLORS = {'D1': '#8638a6', 'D2': '#138a4c', 'Unlabeled': '#bdbdbd'}


def draw(ax, frame):
    for label in ['Unlabeled', 'D1', 'D2']:
        rows = frame[frame.cell_type.eq(label)]
        ax.scatter(rows.umap_1, rows.umap_2, color=COLORS[label],
            s=23 if label == 'Unlabeled' else 35, alpha=.6 if label == 'Unlabeled' else .9,
            edgecolors='white', linewidths=.3)
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
    ax.spines[['top', 'right']].set_visible(False)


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
    masks = [trials.condition.eq(c).to_numpy() for c in CONDITIONS]
    if not all(mask.any() for mask in masks):
        raise ValueError('All four trial categories are required.')
    # Average the original 256D vectors, not their 2D UMAP coordinates.
    means = np.stack([joint[mask].astype(float).mean(0) for mask in masks], axis=1)
    reference = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    rows = units.set_index('id').index.get_indexer(reference.id)
    if (rows < 0).any():
        raise ValueError('Missing reference decoder neurons.')
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        np.testing.assert_allclose(means[rows].reshape(len(rows), -1),
            saved['joint_conditions'], atol=2e-5, rtol=2e-5)
    cp = units.loc[units.ccf_acronym.eq('CP')].copy()
    values = means[cp.index].reshape(-1, means.shape[-1])
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite condition means.')
    xy = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist),
        metric='euclidean', random_state=int(cfg.seed), n_jobs=1).fit_transform(values)
    frame = pd.DataFrame({'unit_id': np.repeat(cp.id.to_numpy(), 4),
        'cell_type': np.repeat(cp.label.where(cp.label.isin(['D1', 'D2']), 'Unlabeled').to_numpy(), 4),
        'condition': np.tile(CONDITIONS, len(cp)),
        'trial_count': np.tile([mask.sum() for mask in masks], len(cp)),
        'umap_1': xy[:, 0], 'umap_2': xy[:, 1]})
    if frame.duplicated(['unit_id', 'condition']).any() or len(frame) != 4 * len(cp):
        raise ValueError('Expected exactly four category means per neuron.')
    frame.to_csv(output / 'coordinates.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    handles = [Line2D([], [], linestyle='', marker='o', color=color, label=label)
               for label, color in COLORS.items()]
    title = 'December 10 · CP joint representation\n1 dot = 1 neuron averaged within 1 trial category'
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    draw(ax, frame)
    ax.set_title(title, fontsize=14)
    ax.legend(handles=handles, frameon=False)
    fig.savefig(output / 'cp_condition_umap.png', dpi=int(cfg.dpi))
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True, constrained_layout=True)
    for ax, condition in zip(axes.flat, CONDITIONS):
        draw(ax, frame[frame.condition.eq(condition)])
        ax.set_title(condition.replace('_', ' · ').title())
    axes[0, 0].legend(handles=handles, frameon=False)
    fig.suptitle(title + '\nSame UMAP coordinates in every panel', fontsize=14)
    fig.savefig(output / 'cp_condition_umap_panels.png', dpi=int(cfg.dpi))
    plt.close(fig)
    print(f'{len(cp)} CP neurons; {len(frame)} category means; features verified against decoding cache.')
    print(f'Trials per category: {dict(zip(CONDITIONS, [int(m.sum()) for m in masks]))}')
    print(output.resolve())
