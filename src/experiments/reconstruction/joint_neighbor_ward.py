"""Ward hierarchies and cosine matrices of neighborhood-averaged joint latents."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list, cut_tree, dendrogram
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score, silhouette_score
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.residual_neighbor_responses import load_responses, standardized_shape


def exact_neighbors(values, anchors, k, batch_size):
    normalized=values/np.linalg.norm(values,axis=1,keepdims=True)
    neighbors=np.empty((len(anchors),k),dtype=np.int64)
    scores=np.empty((len(anchors),k),dtype=np.float32)
    for start in range(0,len(anchors),batch_size):
        query=anchors[start:start+batch_size]
        similarity=normalized[query] @ normalized.T
        similarity[np.arange(len(query)),query]=-np.inf
        candidates=np.argpartition(-similarity,k-1,axis=1)[:,:k]
        candidate_scores=np.take_along_axis(similarity,candidates,axis=1)
        order=np.argsort(-candidate_scores,axis=1,kind='stable')
        neighbors[start:start+len(query)]=np.take_along_axis(candidates,order,axis=1)
        scores[start:start+len(query)]=np.take_along_axis(candidate_scores,order,axis=1)
        print(f'Exact neighbors: {start+len(query)}/{len(anchors)} anchors',flush=True)
    if (neighbors==anchors[:,None]).any():raise ValueError('Self included in neighbors')
    return neighbors,scores


def matrix_figures(vectors, trees, labels, output, cfg):
    orders={k:leaves_list(tree) for k,tree in trees.items()}
    for shared in [False,True]:
        fig,axes=plt.subplots(2,2,figsize=(14,13),layout='constrained')
        for ax,(k,values) in zip(axes.flat,vectors.items()):
            order=orders[cfg.reference_neighbors] if shared else orders[k]
            ordered=values[order]
            sim=np.clip(ordered @ ordered.T,-1,1)
            np.testing.assert_allclose(np.diag(sim),1,atol=1e-6)
            image=ax.imshow(sim,cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest',rasterized=True)
            ax.set(title='Original residual point' if k==0 else f'Mean of {k} nearest joint latents',
                   xlabel='Anchor (Ward order)',ylabel='Anchor (Ward order)',xticks=[],yticks=[])
            if not shared:
                boundaries=np.flatnonzero(np.diff(labels[k][order]))+.5
                for boundary in boundaries:
                    ax.axhline(boundary,color='black',lw=.3,alpha=.6)
                    ax.axvline(boundary,color='black',lw=.3,alpha=.6)
        fig.colorbar(image,ax=axes,shrink=.65,label='Cosine similarity (distance = 1 − similarity)')
        fig.suptitle('Joint-latent similarity after neighborhood averaging\n'+
            (f'All panels use the {cfg.reference_neighbors}-neighbor Ward order' if shared else
             f'Each panel uses its own Ward order; lines mark an illustrative {cfg.display_clusters}-cluster cut'),fontsize=16)
        fig.savefig(output/('cosine_matrices_common_order.png' if shared else 'cosine_matrices_ward_order.png'),dpi=180)
        plt.close(fig)
    return orders


def cluster_figures(frame, labels, tree, raw, predicted, neighbors, anchors, times, output, cfg):
    k=cfg.reference_neighbors
    observed=gaussian_filter1d(raw,1,axis=-1,mode='reflect')
    reconstructed=gaussian_filter1d(predicted,1,axis=-1,mode='reflect')
    average=observed[neighbors[:,:k]].mean(1)
    observed_shapes=standardized_shape(average)
    predicted_shapes=standardized_shape(reconstructed[anchors])
    anchor_shapes=standardized_shape(observed[anchors])
    plot_rows=(cfg.display_clusters+1)//2
    fig,axes=plt.subplots(plot_rows,2,figsize=(15,3.3*plot_rows),layout='constrained',squeeze=False)
    curves,stats=[],[]
    for cluster,ax in enumerate(axes.flat,start=1):
        if cluster>cfg.display_clusters:
            ax.axis('off');continue
        rows=np.flatnonzero(labels==cluster); members=frame.iloc[rows]
        mean=observed_shapes[rows].mean(0); spread=observed_shapes[rows].std(0)
        ax.fill_between(times,mean-spread,mean+spread,color='#287dad',alpha=.14,label='±1 SD across anchors')
        ax.plot(times,mean,color='#287dad',lw=2,label='Mean neighbor-averaged observed shape')
        pred=predicted_shapes[rows].mean(0)
        ax.plot(times,pred,color='#e58a32',lw=2,label='Mean anchor reconstructed shape')
        ax.plot(times,anchor_shapes[rows].mean(0),color='#8a929b',lw=1.3,linestyle='--',label='Mean anchor observed shape')
        ax.axvline(0,color='.6',lw=.7)
        session_fraction=members.session.value_counts(normalize=True).max()
        ax.set(title=f'Cluster {cluster} · {len(rows)} anchors · {members.session.nunique()} sessions',
               xlabel='Time from bout onset (s)',ylabel='Standardized response shape')
        ax.spines[['top','right']].set_visible(False)
        curves.append(pd.DataFrame(dict(cluster=cluster,time_s=times,observed_neighbor_mean=mean,
                       observed_neighbor_sd=spread,reconstructed_anchor_mean=pred,observed_anchor_mean=anchor_shapes[rows].mean(0))))
        stats.append(dict(cluster=cluster,anchors=len(rows),neurons=len(members[['session','unit_id']].drop_duplicates()),
                          sessions=members.session.nunique(),largest_session_fraction=session_fraction))
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle(f'Illustrative {cfg.display_clusters}-cluster cut · {k}-neighbor joint-latent averages\n'
                 'Shape standardized per anchor; 100-ms Gaussian smoothing; shading is variability, not uncertainty',fontsize=16)
    fig.savefig(output/'ward_response_shapes.png',dpi=170);plt.close(fig)
    pd.concat(curves).to_csv(output/'cluster_response_shapes.csv',index=False)
    pd.DataFrame(stats).to_csv(output/'cluster_composition_summary.csv',index=False)
    composition=pd.crosstab(labels,frame.session,normalize='index')
    composition.to_csv(output/'cluster_session_fractions.csv')
    fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained',gridspec_kw={'height_ratios':[1,2]})
    dendrogram(tree,ax=axes[0],no_labels=True,color_threshold=0,above_threshold_color='#394f65')
    axes[0].set(title=f'Ward hierarchy · {k}-neighbor averaged, L2-normalized latents',ylabel='Ward linkage height',xticks=[])
    image=axes[1].imshow(composition.to_numpy(),aspect='auto',cmap='Blues',vmin=0,vmax=1)
    axes[1].set(xticks=range(len(composition.columns)),xticklabels=composition.columns,
                yticks=range(cfg.display_clusters),yticklabels=range(1,cfg.display_clusters+1),ylabel='Illustrative cluster')
    plt.setp(axes[1].get_xticklabels(),rotation=40,ha='right')
    for i in range(len(composition)):
        for j in range(len(composition.columns)):
            axes[1].text(j,i,f'{composition.iloc[i,j]:.0%}',ha='center',va='center',fontsize=8)
    fig.colorbar(image,ax=axes[1],label='Fraction of cluster anchors from session',shrink=.8)
    fig.savefig(output/'ward_hierarchy_sessions.png',dpi=170);plt.close(fig)


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=False);(output/'cache').mkdir()
    OmegaConf.save(cfg,output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    folder=source/'latent_residualization'
    metadata=pd.read_csv(folder/'joint_coordinates.csv')
    with np.load(folder/'cache/joint_residuals.npz') as cache:
        residual,original=cache['residual'],cache['original']
    rng=np.random.default_rng(cfg.seed)
    anchors=np.sort(np.concatenate([rng.choice(rows,min(cfg.anchors_per_neuron,len(rows)),replace=False)
                    for rows in metadata.groupby(['session','unit_id'],sort=True).indices.values()]))
    frame=metadata.iloc[anchors].copy().reset_index(drop=True)
    frame.insert(0,'point_index',anchors)
    nearest,scores=exact_neighbors(residual,anchors,max(cfg.neighbor_counts),cfg.query_batch_size)
    np.savez_compressed(output/'cache/neighbor_indices.npz',anchors=anchors,neighbors=nearest,cosine_similarities=scores)
    vectors,trees,labels,quality={},{},{},[]
    for k in cfg.neighbor_counts:
        average=residual[anchors].copy() if k==0 else residual[nearest[:,:k]].mean(1)
        norms=np.linalg.norm(average,axis=1,keepdims=True)
        if (norms<1e-8).any() or not np.isfinite(average).all():raise ValueError('Invalid averaged vectors')
        values=average/norms
        # Ward operates on Euclidean vectors, never on a condensed cosine distance matrix.
        tree=linkage(values.astype(np.float64),method='ward',metric='euclidean')
        order=leaves_list(tree)
        cluster=cut_tree(tree,n_clusters=cfg.display_clusters).ravel()
        remap={label:i+1 for i,label in enumerate(dict.fromkeys(cluster[order]))}
        cluster=np.array([remap[label] for label in cluster])
        vectors[k],trees[k],labels[k]=values,tree,cluster
        frame[f'cluster_k{k}']=cluster
        positions=np.empty(len(anchors),int);positions[order]=np.arange(len(anchors))
        frame[f'ward_position_k{k}']=positions
        # Verify the cosine/Euclidean relationship on the normalized inputs.
        np.testing.assert_allclose(pdist(values[:100].astype(float),'euclidean')**2,
                                   2*pdist(values[:100].astype(float),'cosine'),atol=1e-6)
        for count in cfg.cluster_counts:
            cut=cut_tree(tree,n_clusters=count).ravel()
            silhouette=silhouette_score(values,cut,metric='euclidean',sample_size=cfg.silhouette_points,random_state=cfg.seed)
            quality.append(dict(neighbors=k,clusters=count,silhouette=silhouette))
        print(f'k={k}: Ward hierarchy complete for {len(anchors)} anchors',flush=True)
    frame.to_csv(output/'anchor_clusters.csv',index=False)
    np.savez_compressed(output/'cache/ward_vectors.npz',**{f'k{k}':v for k,v in vectors.items()})
    np.savez_compressed(output/'cache/ward_linkages.npz',**{f'k{k}':t for k,t in trees.items()})
    quality=pd.DataFrame(quality);quality.to_csv(output/'cluster_quality.csv',index=False)
    stability=pd.DataFrame([[adjusted_rand_score(labels[a],labels[b]) for b in cfg.neighbor_counts]
                           for a in cfg.neighbor_counts],index=cfg.neighbor_counts,columns=cfg.neighbor_counts)
    stability.to_csv(output/'cluster_stability_ari.csv')
    matrix_figures(vectors,trees,labels,output,cfg)
    saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    raw,predicted,times,dt=load_responses(source,metadata,original,saved)
    if not np.isclose(dt,.1):raise ValueError('Expected 100ms response bins')
    cluster_figures(frame,labels[cfg.reference_neighbors],trees[cfg.reference_neighbors],raw,predicted,nearest,anchors,times,output,cfg)
    coarse_cfg=OmegaConf.merge(cfg,{'display_clusters':cfg.coarse_clusters})
    coarse_output=output/f'{cfg.coarse_clusters}_cluster_cut';coarse_output.mkdir()
    coarse_labels=cut_tree(trees[cfg.reference_neighbors],n_clusters=cfg.coarse_clusters).ravel()
    leaf_order=leaves_list(trees[cfg.reference_neighbors])
    mapping={label:i+1 for i,label in enumerate(dict.fromkeys(coarse_labels[leaf_order]))}
    coarse_labels=np.array([mapping[label] for label in coarse_labels])
    frame.assign(coarse_cluster=coarse_labels).to_csv(coarse_output/'anchor_clusters.csv',index=False)
    cluster_figures(frame,coarse_labels,trees[cfg.reference_neighbors],raw,predicted,nearest,anchors,times,coarse_output,coarse_cfg)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for k,table in quality.groupby('neighbors',sort=False):
        axes[0].plot(table.clusters,table.silhouette,marker='o',label='No average' if k==0 else f'{k} neighbors')
    axes[0].set(xlabel='Number of Ward clusters',ylabel='Euclidean silhouette on normalized vectors',title='Separation across hierarchy cuts');axes[0].legend(frameon=False)
    image=axes[1].imshow(stability,cmap='viridis',vmin=0,vmax=1)
    axes[1].set(xticks=range(4),xticklabels=cfg.neighbor_counts,yticks=range(4),yticklabels=cfg.neighbor_counts,
                xlabel='Neighbors averaged (0 = original)',ylabel='Neighbors averaged',title='Partition agreement: illustrative 8-cluster cut')
    for i in range(4):
        for j in range(4):axes[1].text(j,i,f'{stability.iloc[i,j]:.2f}',ha='center',va='center',color='white' if stability.iloc[i,j]<.6 else 'black')
    fig.colorbar(image,ax=axes[1],label='Adjusted Rand index')
    fig.savefig(output/'ward_cluster_diagnostics.png',dpi=170);plt.close(fig)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\n{len(anchors)} fixed anchors: three seeded random retained neuron-trial pairs per neuron, all 1016 neurons/11 sessions.\n'
        'Candidate pool: all 96,373 retained joint points. Exact full-256D cosine neighbors in session+rate residual space; self excluded, unrestricted sessions.\n'
        'Represent each anchor by the arithmetic mean of the original residual vectors of its k nearest neighbors, k=3,5,10. k=0 uses the anchor itself.\n'
        'Normalize the mean vector to unit length AFTER averaging. Neighbor vectors are not individually normalized for the mean.\n'
        'Display cosine similarity; distance is 1 minus similarity. Ward uses Euclidean distance on the normalized averaged vectors.\n'
        'Squared Euclidean distance = 2 times cosine distance for these inputs; Ward is not applied directly to cosine distances.\n'
        'Each k has a separate Ward hierarchy. Common-order plots additionally hold the k=10 order fixed.\n'
        'Eight clusters are an illustrative cut, not an estimated true cluster count. Silhouettes use a fixed seeded 2000-anchor sample, Euclidean metric.\n'
        'Adjusted Rand index compares the eight-cluster partitions across neighborhood sizes on the same anchors.\n'
        'Response prototypes: average observed Hz curves of each anchor\'s ten neighbors, Gaussian sigma100ms, standardize each resulting curve, then mean and SD across anchors.\n'
        'Also display mean standardized anchor observed and original-decoder reconstructed curves. Task labels never enter clustering.\n'
        'Clustering uses a neuron-balanced anchor subset, not all trials; no claims of held-out session generalization or discrete biological classes.\n'
        'Neighborhood averaging itself smooths geometry and neighbors may overlap, so cleaner matrices do not independently prove discrete clusters.\n')
    print(quality.to_string(index=False),flush=True)
    print('Partition agreement:\n'+stability.to_string(),flush=True)
    print(f'Saved: {output}',flush=True)
