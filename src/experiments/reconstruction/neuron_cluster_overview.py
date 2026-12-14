"""Two latent clusters with chronological membership strips outside the matrix."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.cluster import KMeans

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


def plot_cluster_pca(coordinates, output, unit, unit_id, dpi):
    settings = OmegaConf.load(output/f'unit_{unit_id}_settings.yaml')
    variance = settings.pca_explained_variance_ratio
    fig, ax = plt.subplots(figsize=(8, 6.5), layout='constrained')
    for cluster, color in [(1, '#B63B8F'), (2, '#E87500')]:
        chosen = coordinates.cluster.eq(cluster)
        ax.scatter(coordinates.loc[chosen, 'pc1'], coordinates.loc[chosen, 'pc2'],
                   c=color, s=30, alpha=.9, edgecolors='white', linewidths=.3,
                   label=f'Cluster {cluster} ({chosen.sum()} trials)')
    ax.set(xlabel=f'PC1 ({variance[0]:.1%} variance)',
           ylabel=f'PC2 ({variance[1]:.1%} variance)', title='PCA')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='lower left')
    fig.suptitle(f'Unit {unit_id} · {unit.ccf_acronym} · {unit.label}', fontsize=18)
    path = output/f'unit_{unit_id}_pca_clusters.png'
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    trials, units = pd.read_csv(directory/'trials.csv'), pd.read_csv(directory/'units.csv')
    matches = np.flatnonzero(units.id.to_numpy() == cfg.unit_id)
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one unit {cfg.unit_id}.')
    n = int(matches[0])
    unit = units.iloc[n]
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    order = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    vectors = joint[order, n].astype(float)
    del joint
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or (lengths == 0).any():
        raise ValueError('Invalid joint vectors.')
    normalized = vectors / lengths[:,None]
    fitted = KMeans(n_clusters=2, n_init=30, random_state=cfg.seed).fit(normalized)
    labels = fitted.labels_
    # Number the predominantly earlier cluster first, without using time in the fit.
    first = min(range(2), key=lambda c: np.median(np.flatnonzero(labels == c)))
    labels = (labels != first).astype(int)
    coordinates = pd.read_csv(output/f'unit_{cfg.unit_id}_coordinates.csv')
    np.testing.assert_array_equal(coordinates.stored_trial_index, trials.stored_trial_index)
    if not coordinates.unit_id.eq(cfg.unit_id).all():
        raise ValueError('UMAP coordinates belong to a different neuron.')
    similarity = np.clip(normalized @ normalized.T, -1, 1)
    np.testing.assert_allclose(np.diag(similarity), 1, atol=1e-10)
    data_cfg = checkpoint['config']['data']
    factor = round(data_cfg['response_bin_s']/data_cfg['bin_size_s'])
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as saved:
        counts = saved['counts'][order,n].reshape(len(trials),-1,factor).sum(-1)
    colors = ['#B63B8F', '#E87500']
    fig, axes = plt.subplots(1,3,figsize=(18,7.3))
    fig.subplots_adjust(left=.045, right=.985, bottom=.265, top=.85, wspace=.23)
    for c in range(2):
        chosen = labels == c
        axes[0].scatter(coordinates.loc[chosen,'umap1'],coordinates.loc[chosen,'umap2'],
            c=colors[c],s=22,alpha=.9,edgecolors='white',linewidths=.25,
            label=f'Cluster {c+1} ({chosen.sum()} trials)')
    axes[0].set(title='UMAP',xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,fontsize=10)
    total = len(trials)
    sim = axes[1].imshow(similarity,cmap='viridis',vmin=similarity.min(),vmax=1,
        interpolation='nearest',aspect='auto',extent=(.5,total+.5,total+.5,.5))
    for placement, membership in [([-.027,0,.014,1],labels[:,None]),([0,1.012,1,.014],labels[None,:])]:
        strip = axes[1].inset_axes(placement)
        strip.imshow(membership,aspect='auto',interpolation='nearest',cmap=ListedColormap(colors),vmin=0,vmax=1)
        strip.set_axis_off()
    ticks = np.r_[1,np.arange(100,total-50,100),total]
    axes[1].set(title='Joint-representation similarity',xlabel='Trial (chronological)',
                ylabel='Trial (chronological)',xticks=ticks,yticks=ticks)
    axes[1].title.set_y(1.025)
    red = LinearSegmentedColormap.from_list('activity',['#ffffff','#fee0d2','#fc9272','#de2d26','#a50f15'])
    count_limit = max(int(counts.max()),1)
    activity = axes[2].imshow(np.log1p(counts),cmap=red,vmin=0,vmax=np.log1p(count_limit),
        interpolation='nearest',aspect='auto',extent=(data_cfg['response_start_s'],data_cfg['response_stop_s'],total+.5,.5))
    axes[2].axvline(0,color='#368e41',lw=1)
    axes[2].set(title='Observed firing activity',xlabel='Time from lick-bout onset (s)',
                xticks=[-.5,0,1,2,3],yticks=[])
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=10)
    for ax, mappable, label in [(axes[1],sim,'Cosine similarity'),(axes[2],activity,'Spikes per 100-ms bin (log colors)')]:
        position = ax.get_position()
        color_axis = fig.add_axes([position.x0+.02, .12, position.width-.04, .025])
        bar = fig.colorbar(mappable,cax=color_axis,orientation='horizontal')
        bar.set_label(label,fontsize=10)
        bar.ax.tick_params(labelsize=9)
        if mappable is activity:
            values = MaxNLocator(nbins=5,integer=True).tick_values(0,count_limit)
            values = values[(values>=0)&(values<=count_limit)]
            bar.set_ticks(np.log1p(values),labels=[f'{v:g}' for v in values])
    fig.suptitle(f'Unit {cfg.unit_id} · {unit.ccf_acronym} · {unit.label}',x=.5,y=.965,ha='center',fontsize=19)
    path = output/f'unit_{cfg.unit_id}_clustered_similarity_activity.png'
    fig.savefig(path,dpi=cfg.dpi)
    plt.close(fig)
    coordinates['cluster'] = labels+1
    coordinates.to_csv(output/f'unit_{cfg.unit_id}_cluster_assignments.csv',index=False)
    plot_cluster_pca(coordinates, output, unit, cfg.unit_id, cfg.dpi)
    (output/f'unit_{cfg.unit_id}_cluster_runs.csv').unlink(missing_ok=True)
    provenance = OmegaConf.create(dict(source=str(source),unit_id=int(cfg.unit_id),checkpoint_epoch=int(checkpoint['epoch']),
        clustering='K-means, K=2, n_init=30, on L2-normalized original 256D joint vectors. Euclidean squared distance between normalized vectors equals twice cosine distance. No clustering on UMAP coordinates; time only numbers the earlier cluster first.',
        seed=int(cfg.seed),cluster_sizes=np.bincount(labels).tolist(),
        display='Existing UMAP coordinates preserved. Matrix and activity keep chronological order. Cluster strips mark exact membership outside the top and left matrix edges; no cluster outlines inside the matrix. Observed counts use 100-ms bins, no trial averaging.',
        original_umap_settings=str(output/f'unit_{cfg.unit_id}_settings.yaml')))
    OmegaConf.save(provenance,output/f'unit_{cfg.unit_id}_cluster_settings.yaml')
    print(f'Cluster sizes: {np.bincount(labels).tolist()}',flush=True)
    print(path.resolve(),flush=True)
