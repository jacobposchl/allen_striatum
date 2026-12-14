"""Project only a selected neuron's joint vectors, with chronological trial colors."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from umap import UMAP

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    trials, units = pd.read_csv(directory/'trials.csv'), pd.read_csv(directory/'units.csv')
    matches = np.flatnonzero(units.id.to_numpy() == cfg.unit_id)
    if len(matches) != 1:
        raise ValueError(f'Expected one unit {cfg.unit_id}, found {len(matches)}.')
    unit_index = int(matches[0])
    unit = units.iloc[unit_index]
    identities, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identities, states, cfg)
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    vectors = joint[order, unit_index].astype(np.float64)
    del joint
    if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
        raise ValueError('Invalid joint vectors.')
    previous = source/'neuron_similarity_activity'/f'unit_{cfg.unit_id}_trial_order.csv'
    if previous.exists():
        np.testing.assert_array_equal(pd.read_csv(previous).stored_trial_index, trials.stored_trial_index)
    pca = PCA(n_components=2, svd_solver='full')
    principal = pca.fit_transform(vectors)
    print(f'Unit {cfg.unit_id}: projecting {len(vectors)} trials; PCA variance {pca.explained_variance_ratio_.sum():.1%}', flush=True)
    embedded = UMAP(n_components=2, n_neighbors=cfg.umap_neighbors, min_dist=cfg.umap_min_dist,
                    metric=cfg.umap_metric, random_state=cfg.seed, n_jobs=1).fit_transform(vectors)
    if not np.isfinite(principal).all() or not np.isfinite(embedded).all():
        raise ValueError('Nonfinite projection coordinates.')
    output.mkdir(parents=True, exist_ok=True)
    coordinates = trials[['stored_trial_index', 'onset_s', 'condition', 'bout_duration_s']].copy()
    coordinates.insert(0, 'unit_id', int(cfg.unit_id))
    coordinates.insert(1, 'display_trial', np.arange(1, len(trials)+1))
    coordinates['recording_minute'] = trials.onset_s / 60
    coordinates[['pc1', 'pc2']] = principal
    coordinates[['umap1', 'umap2']] = embedded
    coordinates.to_csv(output/f'unit_{cfg.unit_id}_coordinates.csv', index=False)
    minutes = coordinates.recording_minute.to_numpy()
    norm = Normalize(0, np.ceil(minutes.max()/5)*5)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), layout='constrained')
    for ax, points, title in zip(axes, [embedded, principal], ['UMAP', 'PCA']):
        points_plot = ax.scatter(points[:,0], points[:,1], c=minutes, cmap='viridis', norm=norm,
                                s=25, alpha=.9, linewidths=.25, edgecolors='white')
        ax.set_title(title, fontsize=15)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    axes[1].set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',
                ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    fig.colorbar(points_plot, ax=axes, shrink=.82, label='Recording time (min)')
    fig.suptitle(f'December 10 · Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label}\n'
                 f'Joint representation · One point = one trial · {len(trials)} trials', fontsize=15)
    path = output/f'unit_{cfg.unit_id}_umap_pca_time.png'
    fig.savefig(path, dpi=cfg.dpi)
    plt.close(fig)
    provenance = OmegaConf.create(OmegaConf.to_container(cfg))
    provenance.checkpoint_epoch = checkpoint['epoch']
    provenance.input_shape = list(vectors.shape)
    provenance.pca_explained_variance_ratio = pca.explained_variance_ratio_.tolist()
    provenance.method = ('Both projections fit only this neuron across all its trials. Original 256D joint '
        'decoder vectors from the non-repulsion model; no trial averaging, task labels, or cluster labels '
        'used to fit projections. PCA centers raw vectors without feature scaling or vector normalization. '
        'UMAP uses cosine distance, matching the existing cosine-similarity figure. Color is bout onset '
        'time in recording seconds divided by 60. Displayed gaps do not by themselves establish discrete states.')
    OmegaConf.save(provenance, output/f'unit_{cfg.unit_id}_settings.yaml')
    print(path.resolve(), flush=True)
