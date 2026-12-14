"""Categorical sequence geometry with matched anatomy and cell-type views."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from umap import UMAP

from src.experiments.reconstruction.conditional_group_plots import REGION_COLORS, CELL_COLORS


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    # Sorting by unit ID ensures the previous figure's display ordering has no effect.
    frame = pd.read_csv(source / 'response_family_sequences.csv').sort_values('id').reset_index(drop=True)
    columns = sorted((name for name in frame if name.startswith('trial_')),
                     key=lambda name: int(name.split('_')[1]))
    if columns != [f'trial_{i + 1}' for i in range(len(columns))] or not columns:
        raise ValueError('Expected contiguous, chronological trial columns.')
    states = frame[columns].to_numpy()
    if frame.id.duplicated().any() or not np.isin(states, np.arange(1, 7)).all():
        raise ValueError('Expected unique neuron IDs and response-family IDs 1–6.')
    for field, palette in [('ccf_acronym', REGION_COLORS), ('label', CELL_COLORS)]:
        if not frame[field].isin(palette).all():
            raise ValueError(f'Unexpected metadata in {field}.')
    mapping = pd.read_csv(source / 'response_family_sequence_trials.csv')
    if len(mapping) != len(columns) or not np.all(np.diff(mapping.onset_s) >= 0):
        raise ValueError('Trial metadata does not match chronological sequences.')
    states = states.astype(int) - 1
    # Six indicators per trial avoid treating family numbers as ordered quantities.
    one_hot = np.eye(6, dtype=np.float32)[states].reshape(len(frame), -1)
    distances = squareform(pdist(states, metric='hamming'))
    # Squared Euclidean distance on one-hot sequences is twice the mismatch count.
    assert np.allclose(squareform(pdist(one_hot, metric='sqeuclidean')),
                       2 * len(columns) * distances)
    print(f'Projecting {len(frame)} neurons × {len(columns)} trials × 6 indicators.', flush=True)
    pca = PCA(n_components=2, svd_solver='full')
    pca_coordinates = pca.fit_transform(one_hot)
    umap_coordinates = UMAP(n_components=2, n_neighbors=cfg.umap_neighbors,
                            min_dist=cfg.umap_min_dist, metric='precomputed',
                            random_state=cfg.seed, n_jobs=1).fit_transform(distances)
    if not np.isfinite(pca_coordinates).all() or not np.isfinite(umap_coordinates).all():
        raise ValueError('Nonfinite projection coordinates.')
    output.mkdir(parents=True, exist_ok=True)
    coordinates = frame[['id', 'ccf_acronym', 'label']].copy()
    coordinates[['PC1', 'PC2']] = pca_coordinates
    coordinates[['UMAP1', 'UMAP2']] = umap_coordinates
    coordinates.to_csv(output / 'neuron_sequence_coordinates.csv', index=False)
    pd.DataFrame({'component': ['PC1', 'PC2'],
                  'explained_variance_fraction': pca.explained_variance_ratio_}).to_csv(
                      output / 'pca_variance.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')

    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 11))
        fig.subplots_adjust(left=.08, right=.98, top=.83, bottom=.07, wspace=.23, hspace=.35)
        # Fixed draw order for both metadata views; no positional jitter or refitting.
        draw = np.random.default_rng(cfg.seed).permutation(len(frame))
        for row, (name, points) in enumerate([('PCA', pca_coordinates), ('UMAP', umap_coordinates)]):
            for col, (field, title, palette) in enumerate([
                    ('ccf_acronym', 'Anatomical region', REGION_COLORS),
                    ('label', 'Cell type', CELL_COLORS)]):
                ax = axes[row, col]
                colors = [palette[value] for value in frame.iloc[draw][field]]
                ax.scatter(points[draw, 0], points[draw, 1], c=colors, s=25,
                           alpha=.85, edgecolors='white', linewidths=.25)
                ax.set_title(f'{name} · {title}')
                if row == 0:
                    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
                else:
                    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
                if row == 0:
                    handles = [Line2D([], [], marker='o', linestyle='', color=color,
                                      label=f'{label} (n={frame[field].eq(label).sum()})')
                               for label, color in palette.items()]
                    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.10),
                              ncol=len(palette), frameon=False, fontsize=10)
        fig.suptitle('December 10 · Geometry of response-family sequences', fontsize=20, y=.98)
        fig.text(.5, .94, f'One point per neuron · {len(frame)} neurons · All {len(columns)} trials · Same coordinates across colorings', ha='center')
        fig.savefig(output / 'response_sequence_pca_umap.png', dpi=cfg.dpi,
                    bbox_inches='tight', facecolor='white')
        plt.close(fig)
    print(f'PCA variance: {pca.explained_variance_ratio_}; total {pca.explained_variance_ratio_.sum():.3%}', flush=True)
    print(f'Unique full-session sequences: {len(np.unique(states, axis=0))}/{len(frame)}', flush=True)
    print(f'Completed: {output / "response_sequence_pca_umap.png"}', flush=True)
