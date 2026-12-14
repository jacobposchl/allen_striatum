"""Additional linear PCA pairs and a joint five-dimensional neuron UMAP."""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from umap import UMAP
from omegaconf import OmegaConf


def component_grid(frame, values, pairs, space, field, output, variance=None):
    palettes = {
        'session':dict(zip(sorted(frame.session.unique()),plt.get_cmap('tab20').colors)),
        'cell_type':{'Untagged':'#C3C7CD','D1':'#8E44AD','D2':'#15976E'},
        'region':{'CP':'#3976af','ACB':'#e68a37'},
    }
    labels={'firing_rate_hz':'Full-session mean firing rate','session':'Session',
            'cell_type':'Cell type','region':'CP / ACB'}
    columns=3 if space=='PCA' else 5
    rows=int(np.ceil(len(pairs)/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(5.1*columns,4.6*rows),squeeze=False)
    order=np.random.default_rng(17).permutation(len(frame))
    if field=='cell_type':
        # Tagged cells remain visible above the more numerous untagged points.
        order=np.r_[order[frame.cell_type.iloc[order].to_numpy()=='Untagged'],
                    order[frame.cell_type.iloc[order].to_numpy()!='Untagged']]
    rate_norm=Normalize(0,np.log1p(frame.firing_rate_hz.max()))
    colors=np.log1p(frame.firing_rate_hz) if field=='firing_rate_hz' else frame[field].map(palettes[field])
    if colors.isna().any(): raise ValueError('Unknown color labels')
    for ax,(a,b) in zip(axes.flat,pairs):
        kwargs=dict(cmap='viridis',norm=rate_norm) if field=='firing_rate_hz' else {}
        ax.scatter(values[order,a],values[order,b],c=colors.iloc[order],s=9,alpha=.8,linewidths=0,**kwargs)
        x=f'PC{a+1} ({variance[a]:.2%})' if space=='PCA' else f'UMAP component {a+1}'
        y=f'PC{b+1} ({variance[b]:.2%})' if space=='PCA' else f'UMAP component {b+1}'
        ax.set(xlabel=x,ylabel=y)
        ax.spines[['top','right']].set_visible(False)
        if space=='UMAP': ax.set(xticks=[],yticks=[])
    for ax in axes.flat[len(pairs):]: ax.set_axis_off()
    if field=='firing_rate_hz':
        barax=fig.add_axes([.39,.071,.24,.014])
        bar=fig.colorbar(plt.cm.ScalarMappable(norm=rate_norm,cmap='viridis'),cax=barax,orientation='horizontal')
        ticks=np.array([0,1,3,10,30,100]);ticks=ticks[ticks<=frame.firing_rate_hz.max()]
        bar.set_ticks(np.log1p(ticks),labels=[str(t) for t in ticks]);bar.set_label('Hz / neuron; log color scale')
    else:
        handles=[Line2D([],[],marker='o',ls='',color=color,label=label,markersize=6)
                 for label,color in palettes[field].items()]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=6,frameon=False,fontsize=10)
    detail = 'Centered original 128D neuron latents; no feature scaling or whitening.' if space=='PCA' else (
        'One joint 5D UMAP fit; all 10 coordinate pairs. Cosine metric · 30 neighbors · min_dist 0.15 · seed 17.')
    fig.suptitle(f'Neuron {space} components · {labels[field]}',fontsize=21,weight='bold',y=.985)
    fig.text(.5,.944,f'{len(frame):,} CP/ACB neurons · {frame.session.nunique()} sessions · latest 50-epoch model',ha='center',fontsize=12)
    note = detail if space=='PCA' else detail+'\nUMAP axes have no variance ranking; this is a new 5D fit, not additional axes of the previous 2D map.'
    fig.text(.045,.012,note,fontsize=10,color='#526171')
    fig.subplots_adjust(left=.06,right=.98,top=.895,bottom=.17,hspace=.35,wspace=.32)
    fig.savefig(output,dpi=180,facecolor='white');plt.close(fig)


def run(source):
    source=Path(source);cfg=OmegaConf.load(source/'config.yaml')
    output=source/'neuron_component_views';output.mkdir(exist_ok=True)
    keys=['session','unit_id','source_unit_row']
    arrays,tables=[],[]
    for record in pd.read_csv(source/'recordings.csv').itertuples():
        units=pd.read_csv(source/'recordings'/record.session/'units.csv')
        tables.append(pd.DataFrame(dict(session=record.session,unit_id=units.id,source_unit_row=units.source_unit_row)))
        with np.load(source/'epochs'/f'epoch_{cfg.epochs:02d}'/f'{record.session}_embeddings.npz') as z:
            values=z['static_embeddings'].copy()
        if len(values)!=len(units): raise ValueError('Neuron identity count mismatch')
        arrays.append(values)
    identities=np.concatenate(arrays)
    metadata=pd.read_csv(source/'joint_neuron_latent_maps/neuron_umap_coordinates.csv').drop(columns=['umap_1','umap_2'])
    frame=pd.concat(tables,ignore_index=True).merge(metadata,on=keys,validate='one_to_one',how='left',sort=False)
    if frame.isna().any().any() or not np.isfinite(identities).all(): raise ValueError('Missing metadata or nonfinite latents')
    pca=PCA(svd_solver='full');scores=pca.fit_transform(identities)
    explained=pca.explained_variance_ratio_
    pd.DataFrame(dict(component=np.arange(1,len(explained)+1),variance_explained=explained,
                      cumulative_variance=explained.cumsum())).to_csv(output/'pca_variance.csv',index=False)
    settings=dict(source=str(source),epoch=int(cfg.epochs),neurons=len(frame),pca=dict(center=True,scale=False,whiten=False,display_components=12),
                  umap=dict(n_components=5,n_neighbors=30,min_dist=.15,metric='cosine',n_epochs=300,random_state=17,n_jobs=1))
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    print(f'Fitting 5D UMAP for {len(frame)} neurons × {identities.shape[1]} features.',flush=True)
    embedding=UMAP(**settings['umap']).fit_transform(identities)
    if not np.isfinite(embedding).all(): raise ValueError('Nonfinite UMAP coordinates')
    for i in range(12): frame[f'pc_{i+1}']=scores[:,i]
    for i in range(5): frame[f'umap5d_{i+1}']=embedding[:,i]
    frame.to_csv(output/'neuron_component_coordinates.csv',index=False)
    for field in ['firing_rate_hz','session','cell_type','region']:
        component_grid(frame,scores,[(i,i+1) for i in range(0,12,2)],'PCA',field,
                       output/f'pca_pairs_{field}.png',variance=explained)
        component_grid(frame,embedding,list(combinations(range(5),2)),'UMAP',field,
                       output/f'umap5d_pairs_{field}.png')
    # A compact spectrum makes the diminishing variance of later PCs explicit.
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].bar(np.arange(1,21),100*explained[:20],color='#3976af')
    axes[0].set(title='Variance explained per PC',xlabel='PC',ylabel='Variance (%)',xticks=[1,5,10,15,20])
    axes[1].plot(np.arange(1,21),100*explained[:20].cumsum(),'o-',color='#3976af',ms=3)
    axes[1].set(title='Cumulative variance',xlabel='Number of PCs',ylabel='Variance (%)',xticks=[1,5,10,15,20])
    for ax in axes: ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(output/'pca_spectrum.png',dpi=180);plt.close(fig)
    print('Cumulative PCA variance:',{i:round(float(explained[:i].sum()),5) for i in [2,4,6,8,12]},flush=True)
    print(f'Completed: {output}',flush=True)
