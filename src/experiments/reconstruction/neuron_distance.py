"""Cosine-distance matrix of final neuron identities with Ward leaf ordering."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from omegaconf import OmegaConf


def run(source):
    source = Path(source)
    cfg = OmegaConf.load(source/'config.yaml')
    output = source/'neuron_distance'
    output.mkdir(exist_ok=True)
    arrays, frames = [], []
    for record in pd.read_csv(source/'recordings.csv').itertuples():
        units = pd.read_csv(source/'recordings'/record.session/'units.csv')
        with np.load(source/'epochs'/f'epoch_{cfg.epochs:02d}'/f'{record.session}_embeddings.npz') as saved:
            values = saved['static_embeddings'].astype(np.float64)
        if len(values) != len(units):
            raise ValueError('Neuron metadata and latent rows disagree')
        frames.append(pd.DataFrame(dict(session=record.session, animal=str(record.recording_id).split('_')[0],
            unit_id=units.id, source_unit_row=units.source_unit_row,
            cell_type=units.label.replace({'Unlabeled':'Untagged'}), region=units.ccf_acronym)))
        arrays.append(values)
    values = np.concatenate(arrays)
    frame = pd.concat(frames, ignore_index=True)
    norms = np.linalg.norm(values,axis=1,keepdims=True)
    if not np.isfinite(values).all() or (norms == 0).any():
        raise ValueError('Invalid neuron vectors for cosine distance')
    normalized = values/norms
    distance = squareform(pdist(normalized,metric='cosine'))
    # Ward requires Euclidean geometry: on unit vectors squared Euclidean distance = 2*cosine distance.
    tree = linkage(normalized,method='ward',metric='euclidean',optimal_ordering=True)
    order = leaves_list(tree)
    np.testing.assert_allclose(distance,distance.T,atol=1e-12)
    np.testing.assert_array_equal(distance.diagonal(),np.zeros(len(values)))
    if distance.min() < -1e-10 or distance.max() > 2+1e-10:
        raise ValueError('Cosine distances outside [0,2]')
    np.testing.assert_allclose(squareform(pdist(normalized))**2,2*distance,atol=1e-12)
    rate = pd.read_csv(source/'joint_neuron_latent_maps/neuron_umap_coordinates.csv')
    frame = frame.merge(rate[['session','unit_id','source_unit_row','firing_rate_hz']],
                        on=['session','unit_id','source_unit_row'],validate='one_to_one',how='left',sort=False)
    if frame.firing_rate_hz.isna().any(): raise ValueError('Missing firing rates')
    ordered = frame.iloc[order].copy()
    ordered.insert(0,'cluster_position',np.arange(len(frame)))
    ordered.insert(1,'original_index',order)
    ordered.to_csv(output/'neuron_order.csv',index=False)
    np.savez_compressed(output/'neuron_cosine_distances.npz',
                        cosine_distance=distance.astype(np.float32),leaf_order=order,ward_linkage=tree)
    palettes = {
        'animal':dict(zip(sorted(frame.animal.unique()),['#365C99','#B36332','#82559C','#27877E'])),
        'session':dict(zip(sorted(frame.session.unique()),plt.get_cmap('tab20').colors)),
        'cell_type':{'D1':'#8E44AD','D2':'#15976E','Untagged':'#BFC4CA'},
        'region':{'CP':'#3976af','ACB':'#e68a37'},
    }
    fig = plt.figure(figsize=(15,13))
    grid = fig.add_gridspec(7,2,width_ratios=[10,2.4],height_ratios=[1.1,.16,.16,.16,.16,.16,8.2],
                           left=.10,right=.97,bottom=.11,top=.89,hspace=.055,wspace=.10)
    ax = fig.add_subplot(grid[0,0])
    result = dendrogram(tree,ax=ax,no_labels=True,color_threshold=0,above_threshold_color='#596674')
    np.testing.assert_array_equal(result['leaves'],order)
    ax.set_axis_off()
    for i,field in enumerate(['animal','session','cell_type','region']):
        ax=fig.add_subplot(grid[i+1,0])
        colors=np.array([to_rgba(palettes[field][x]) for x in ordered[field]])
        ax.imshow(colors[None],aspect='auto',interpolation='nearest')
        ax.set(xticks=[],yticks=[])
        ax.set_ylabel(field.replace('_',' ').capitalize(),rotation=0,ha='right',va='center',labelpad=8,fontsize=10)
        for spine in ax.spines.values(): spine.set_visible(False)
    ax=fig.add_subplot(grid[5,0])
    rate_norm=Normalize(0,np.log1p(frame.firing_rate_hz.max()))
    ax.imshow(np.log1p(ordered.firing_rate_hz.to_numpy())[None],cmap='viridis',norm=rate_norm,
              aspect='auto',interpolation='nearest')
    ax.set(xticks=[],yticks=[]); ax.set_ylabel('Mean FR',rotation=0,ha='right',va='center',labelpad=8,fontsize=10)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax=fig.add_subplot(grid[6,0])
    image=ax.imshow(distance[np.ix_(order,order)],cmap='viridis',vmin=0,vmax=2,interpolation='nearest',aspect='auto')
    ax.set(xlabel='Neuron index in clustering order',ylabel='Neuron index in clustering order')
    legend=fig.add_subplot(grid[:,1]); legend.set_axis_off()
    y=.97
    for field in ['animal','session','cell_type','region']:
        legend.text(.02,y,field.replace('_',' ').capitalize(),weight='bold',transform=legend.transAxes,fontsize=10)
        y-=.027
        for name,color in palettes[field].items():
            legend.plot(.06,y,marker='s',color=color,ms=8,transform=legend.transAxes)
            legend.text(.14,y,name,va='center',transform=legend.transAxes,fontsize=9)
            y-=.026
        y-=.014
    barax=legend.inset_axes([.04,.10,.10,.16])
    bar=fig.colorbar(image,cax=barax,ticks=[0,.5,1,1.5,2]); bar.set_label('Cosine distance (1 − cosine similarity)',fontsize=9)
    barax=legend.inset_axes([.04,.025,.85,.018])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=rate_norm,cmap='viridis'),cax=barax,orientation='horizontal')
    ticks=np.array([0,1,3,10,30,100]); ticks=ticks[ticks<=frame.firing_rate_hz.max()]
    bar.set_ticks(np.log1p(ticks),labels=[str(t) for t in ticks]); bar.set_label('Mean firing rate (Hz; log colors)',fontsize=9)
    fig.suptitle('Neuron latent cosine distance · latest 50-epoch model',fontsize=20,weight='bold',y=.97)
    fig.text(.5,.934,f'{len(frame):,} CP/ACB neurons · {frame.session.nunique()} sessions · original {values.shape[1]}D neuron latents',ha='center',fontsize=12)
    fig.text(.10,.045,'Darker = more similar; diagonal = 0. Both axes use the same Ward clustering order.\n'
             'Ward uses Euclidean distances on L2-normalized latents; the displayed matrix contains cosine distances.\n'
             'No UMAP or PCA projection. Mean firing rate uses all eligible session context windows.',fontsize=10,color='#526171')
    fig.savefig(output/'neuron_cosine_distance.png',dpi=200,facecolor='white');plt.close(fig)
    upper=distance[np.triu_indices(len(frame),1)]
    print(f'Saved {len(frame)} × {len(frame)} cosine distances; off-diagonal range {upper.min():.5f}–{upper.max():.5f}.')
    print(f'Figure: {output/"neuron_cosine_distance.png"}')
