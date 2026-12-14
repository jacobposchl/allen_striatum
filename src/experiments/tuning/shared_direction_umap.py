"""Display each trial embedding's position along the saved pooled ridge axis."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.trial_embedding_clusters import load_embeddings


def run(cfg):
    embedding_cfg = OmegaConf.load(cfg.embedding_config)
    parent = Path(embedding_cfg.output)/'trial_level/embedding_clusters'
    frame = pd.read_csv(parent/'point_assignments.csv')
    vectors, _, _ = load_embeddings(Path(embedding_cfg.source), frame)
    output = Path(cfg.output)/'pooled'
    with np.load(output/'cache/shared_direction.npz') as cache:
        coefficient = cache['coefficient']
        intercept = float(cache['intercept'])
    assert coefficient.shape == (128,)
    scores = vectors.astype(float)@coefficient+intercept
    assert np.isfinite(scores).all()
    # A single affine scale preserves the direction and the preceding PSTH ordering.
    frame['shared_direction_score'] = scores
    frame['unit_direction_projection'] = (scores-intercept)/np.linalg.norm(coefficient)
    lower, upper = np.quantile(scores,[.01,.99])
    norm = Normalize(vmin=float(lower),vmax=float(upper))
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(2,2,figsize=(12,10))
    rng = np.random.default_rng(cfg.seed)
    for condition, ax in zip(CONDITIONS, axes.ravel()):
        part = frame[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        ax.scatter(part.umap_1,part.umap_2,c=part.shared_direction_score,cmap=cmap,norm=norm,s=3,alpha=.85,linewidths=0)
        ax.set(title=f'{condition.replace("_"," · ").upper()}\n{len(part):,} unit–trial points',
               xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Time-varying neuron embeddings · position along the shared direction',fontsize=16)
    fig.subplots_adjust(left=.05,right=.86,top=.88,bottom=.13,wspace=.08,hspace=.27)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.9,.27,.018,.47]),
                 label='Shared-direction score (higher → more 598-like predicted response)',extend='both')
    fig.text(.07,.025,'Same UMAP coordinates and zero-spike exclusion. One saved 128D direction and one color scale across all conditions.\n'
             'Each point uses its own trial embedding: score = w·embedding + intercept; colors can vary across trials of one neuron.\n'
             'Color limits: pooled 1st–99th percentiles; extreme 1% at each end saturated. All points retained.\n'
             'Direction fitted to neuron–condition means and −1 to +3 s bout-PSTH correlations; trial-level scores are descriptive, not measured r.',fontsize=9)
    fig.savefig(output/'umap_shared_embedding_direction.png',dpi=180);plt.close(fig)
    frame.to_csv(output/'shared_direction_point_scores.csv',index=False)
    # Check that the mean of point projections equals projection of each neuron mean.
    for _, part in frame.groupby(['condition','unit_id']):
        np.testing.assert_allclose(part.shared_direction_score.mean(),vectors[part.index].astype(float).mean(0)@coefficient+intercept,atol=1e-10)
    print(f'Projected {len(frame):,} points; shared score range {scores.min():.3f} to {scores.max():.3f}.')
