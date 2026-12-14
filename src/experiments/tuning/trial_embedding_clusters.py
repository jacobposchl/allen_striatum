"""Unsupervised clustering in 128D; saved UMAP coordinates are display-only."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def load_embeddings(source, frame):
    """Recover the normalized trial vectors used for clustering and projection."""
    trials=pd.read_csv(source/'trials.csv');units=pd.read_csv(source/'units.csv')
    ti=pd.Series(np.arange(len(trials)),index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    ui=pd.Series(np.arange(len(units)),index=units.id).loc[frame.unit_id].to_numpy()
    np.testing.assert_allclose(frame.cue_time_s,trials.goCue_start_time.to_numpy()[ti])
    with np.load(source/'cache/trained_full.npz') as cache:
        np.testing.assert_array_equal(cache['unit_indices'],np.arange(len(units)))
        vectors=cache['embedding'][ti,:,ui].astype(np.float32)
    vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
    vectors=vectors.mean(axis=1)
    vectors/=np.linalg.norm(vectors,axis=1,keepdims=True)
    assert np.isfinite(vectors).all() and vectors.shape==(len(frame),128)
    with np.load(source/'cache/behavior_controls.npz') as cache:
        counts=cache['rates'][ti,:,ui]
    np.testing.assert_allclose(counts.sum(1),frame.cue_window_spike_count)
    assert (counts.sum(1)>0).all()
    return vectors, counts, units.iloc[ui]


def run(cfg):
    embedding_cfg=OmegaConf.load(cfg.embedding_config)
    source=Path(embedding_cfg.source)
    parent=Path(embedding_cfg.output)/'trial_level'
    output=parent/'embedding_clusters';output.mkdir(exist_ok=True)
    frame=pd.read_csv(parent/'trial_neuron_umap_coordinates.csv')
    vectors, counts, units=load_embeddings(source, frame)
    frame['activity']=np.where(counts[:,0]==0,'post_only',np.where(counts[:,1]==0,'pre_only','both'))
    frame['region']=units.ccf_acronym.to_numpy()
    frame['cell_label']=units.label.to_numpy()
    scores=[];summary=[];centers={};rng=np.random.default_rng(cfg.seed)
    fig,axes=plt.subplots(2,2,figsize=(12,10));palette=plt.get_cmap('tab10')
    with threadpool_limits(limits=cfg.cpu_threads):
        for condition,ax in zip(CONDITIONS,axes.ravel()):
            ids=np.flatnonzero(frame.condition.eq(condition));x=vectors[ids]
            sample=rng.choice(len(x),min(cfg.silhouette_sample,len(x)),replace=False)
            best_score=-np.inf;best=None
            for k in cfg.cluster_counts:
                model=KMeans(n_clusters=k,n_init=cfg.n_init,random_state=cfg.seed).fit(x)
                labels=model.labels_;smallest=np.bincount(labels,minlength=k).min()/len(x)
                score=silhouette_score(x[sample],labels[sample],metric='cosine')
                eligible=smallest>=cfg.minimum_cluster_fraction
                scores.append(dict(condition=condition,k=k,cosine_silhouette=score,
                                   minimum_cluster_fraction=smallest,eligible=eligible))
                if eligible and score>best_score:
                    best_score=score;best=model
            if best is None: raise ValueError(f'No eligible clustering for {condition}')
            part=frame.iloc[ids]
            # Number clusters reproducibly by mean spike count, not by UMAP position.
            order=sorted(range(best.n_clusters),key=lambda g:(part.cue_window_spike_count.to_numpy()[best.labels_==g].mean(),g))
            mapping={old:new+1 for new,old in enumerate(order)}
            labels=np.array([mapping[label] for label in best.labels_])
            frame.loc[frame.index[ids],'embedding_cluster']=labels
            centers[condition]=best.cluster_centers_[order]
            for group in range(1,best.n_clusters+1):
                members=part.iloc[np.flatnonzero(labels==group)]
                summary.append(dict(condition=condition,embedding_cluster=group,points=len(members),
                                    units=members.unit_id.nunique(),trials=members.stored_trial_index.nunique(),
                                    median_spikes=members.cue_window_spike_count.median(),
                                    pre_only_fraction=members.activity.eq('pre_only').mean(),
                                    post_only_fraction=members.activity.eq('post_only').mean(),
                                    both_fraction=members.activity.eq('both').mean(),
                                    cp_fraction=members.region.eq('CP').mean(),
                                    median_recording_min=members.cue_time_s.median()/60,
                                    median_peak_lag_s=members.peak_lag_s.median()))
            drawing=rng.permutation(len(part));coords=part[['umap_1','umap_2']].to_numpy()
            ax.scatter(coords[drawing,0],coords[drawing,1],c=[palette(g-1) for g in labels[drawing]],s=3,alpha=.75,linewidths=0)
            for group in range(1,best.n_clusters+1):
                ax.scatter([],[],color=palette(group-1),s=25,label=f'E{group}: {(labels==group).sum():,}')
            ax.legend(frameon=False,fontsize=8,markerscale=1,loc='best',ncol=2 if best.n_clusters>5 else 1)
            ax.set(title=f'{condition.replace("_"," · ").upper()}\n{len(part):,} unit–trial points · {best.n_clusters} embedding clusters',
                   xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
            ax.spines[['top','right']].set_visible(False)
            print(f'{condition}: k={best.n_clusters}, sampled cosine silhouette={best_score:.3f}',flush=True)
    frame['embedding_cluster']=frame.embedding_cluster.astype(int)
    fig.suptitle('Time-varying learned neuron embeddings · embedding clusters',fontsize=17)
    fig.tight_layout(rect=(0,.085,1,.94))
    fig.text(.07,.025,'Same UMAP coordinates and zero-spike exclusion. K-means fits L2-normalized 128D embeddings, not the 2D UMAP.\n'
             'Choose k=2–10 by cosine silhouette on a fixed 2,000-point sample per condition; each group must contain ≥1% of points.\n'
             'Independent clustering per condition; E labels do not identify matching groups across panels. No lick-lag labels used.',fontsize=9)
    fig.savefig(output/'trial_neuron_umap_by_embedding_cluster.png',dpi=180);plt.close(fig)
    frame.to_csv(output/'point_assignments.csv',index=False)
    pd.DataFrame(scores).to_csv(output/'cluster_selection.csv',index=False)
    pd.DataFrame(summary).to_csv(output/'cluster_summary.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/centroids.npz',**centers)
    OmegaConf.save(cfg,output/'config.yaml')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


def plot_pca(cfg):
    """Project the same points onto PC1/PC2, retaining the saved 128D clusters."""
    from sklearn.decomposition import PCA

    embedding_cfg=OmegaConf.load(cfg.embedding_config)
    output=Path(embedding_cfg.output)/'trial_level/embedding_clusters'
    frame=pd.read_csv(output/'point_assignments.csv')
    vectors, _, _=load_embeddings(Path(embedding_cfg.source), frame)
    fig, axes=plt.subplots(2,2,figsize=(12,10))
    palette=plt.get_cmap('tab10');rng=np.random.default_rng(cfg.seed)
    variance=[]
    with threadpool_limits(limits=cfg.cpu_threads):
        for condition, ax in zip(CONDITIONS, axes.ravel()):
            ids=np.flatnonzero(frame.condition.eq(condition))
            model=PCA(n_components=2,svd_solver='full')
            coords=model.fit_transform(vectors[ids])
            assert np.isfinite(coords).all()
            frame.loc[ids,['pc1','pc2']]=coords
            ratios=model.explained_variance_ratio_
            variance.append(dict(condition=condition,pc1_fraction=ratios[0],pc2_fraction=ratios[1],combined_fraction=ratios.sum()))
            labels=frame.iloc[ids].embedding_cluster.to_numpy()
            drawing=rng.permutation(len(ids))
            ax.scatter(coords[drawing,0],coords[drawing,1],c=[palette(g-1) for g in labels[drawing]],s=3,alpha=.65,linewidths=0)
            for group in sorted(np.unique(labels)):
                ax.scatter([],[],color=palette(group-1),s=25,label=f'E{group}: {(labels==group).sum():,}')
            ax.legend(frameon=False,fontsize=9)
            ax.set(title=f'{condition.replace("_"," · ").upper()}\n{len(ids):,} unit–trial points',
                   xlabel=f'PC1 ({ratios[0]:.1%} variance)',ylabel=f'PC2 ({ratios[1]:.1%} variance)')
            ax.set_aspect('equal',adjustable='box')
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Time-varying learned neuron embeddings · PCA',fontsize=18)
    fig.tight_layout(rect=(0,.075,1,.95))
    fig.text(.07,.025,'Same points, normalized 128D embeddings, and cluster assignments as the UMAP; zero-spike windows excluded.\n'
             'PCA fitted separately per condition, with feature centering and no feature scaling. Colors show existing embedding clusters.',fontsize=9)
    fig.savefig(output/'trial_neuron_pca_by_embedding_cluster.png',dpi=180);plt.close(fig)
    frame.to_csv(output/'pca_point_coordinates.csv',index=False)
    pd.DataFrame(variance).to_csv(output/'pca_explained_variance.csv',index=False)
    print(pd.DataFrame(variance).to_string(index=False))
