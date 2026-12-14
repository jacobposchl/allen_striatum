"""Display local peak lags in a learned-embedding-derived neuron order."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(cfg):
    timing, output = Path(cfg.timing_source), Path(cfg.output)
    cohort = pd.read_csv(output/'neuron_umap_coordinates.csv')
    units = pd.read_csv(timing/'units.csv')
    with np.load(timing/'cache/profiles.npz') as data:
        lag, signed_r, boundary = data['lag'], data['signed_r'], data['boundary']
        centers = (data['starts'] + data['stops']) / 120
    half_step = np.median(np.diff(centers))/2
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#dddddd')
    norm = SymLogNorm(linthresh=.05,vmin=-1,vmax=1,base=10)
    labels = ['CP','ACB','D1','D2','Unlabeled']
    colors = ['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    fig, axes = plt.subplots(2,2,figsize=(16,13),sharex=True)
    ordered = []
    with np.load(output/'cache/condition_mean_embeddings.npz') as cache:
        for c, (condition, ax) in enumerate(zip(CONDITIONS,axes.ravel())):
            ids = cache[condition+'_unit_id']
            vectors = cache[condition]
            assert len(ids)==len(np.unique(ids)) and np.isfinite(vectors).all()
            part = cohort.loc[cohort.condition.eq(condition)].set_index('unit_id').loc[ids].reset_index()
            distances = np.clip(pdist(vectors,metric='cosine'),0,2)
            tree = linkage(distances,method='average',optimal_ordering=True)
            order = leaves_list(tree)
            part = part.iloc[order].copy()
            part['embedding_row_rank'] = np.arange(len(part))
            ordered.append(part)
            rows = part.unit_index.to_numpy()
            np.testing.assert_array_equal(part.unit_id,units.iloc[rows].id)
            assert set(part.unit_id)==set(cohort.loc[cohort.condition.eq(condition),'unit_id'])
            im = ax.imshow(lag[c,rows],aspect='auto',interpolation='nearest',cmap=cmap,norm=norm,
                           extent=[centers[0]-half_step,centers[-1]+half_step,len(rows),0])
            for x, column, names, palette in [(-.08,'region',labels[:2],colors[:2]),
                                             (-.045,'cell_label',labels[2:],colors[2:])]:
                codes = part[column].map({name:i for i,name in enumerate(names)})
                assert codes.notna().all()
                strip = ax.inset_axes([x,0,.025,1])
                strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',
                             cmap=ListedColormap(palette),vmin=-.5,vmax=len(names)-.5,
                             extent=[0,1,len(rows),0])
                strip.set_axis_off()
            r,t = np.where(boundary[c,rows])
            ax.scatter(centers[t],r+.5,marker='^',s=5,c='black',alpha=.5)
            r,t = np.where(np.isfinite(lag[c,rows]) & (signed_r[c,rows]<0))
            ax.scatter(centers[t],r+.5,marker='.',s=4,c='black',alpha=.65)
            ticks = np.unique([0,len(rows)//2,len(rows)-1])
            ax.set(xlim=(0,75),xticks=[0,15,30,45,60,75],yticks=ticks+.5,yticklabels=ticks+1,
                   xlabel='Recording time (min)',ylabel='Neuron rank by embedding similarity',
                   title=f'{condition.replace("_"," · ").upper()} · {len(rows)} units')
            ax.tick_params(axis='y',pad=40,length=0)
            ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.12,right=.87,top=.9,bottom=.15,hspace=.25,wspace=.38)
    cax = fig.add_axes([.91,.27,.016,.47])
    ticks = [-1,-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1]
    bar = fig.colorbar(im,cax=cax,ticks=ticks,label='Peak lag (s) · symmetric log colors')
    bar.ax.set_yticklabels([f'{t:g}' for t in ticks])
    fig.suptitle('December 10 · Lick timing ordered by learned neuron embedding similarity',fontsize=17)
    fig.legend(handles=[Patch(color=v,label=k) for k,v in zip(labels,colors)],loc='upper center',
               bbox_to_anchor=(.5,.96),ncol=5,frameon=False,title='Region and cell labels are annotations, not sorting criteria')
    fig.text(.1,.04,'Row order: cosine distance of condition-averaged 128D learned neuron embeddings; average linkage with optimal leaf ordering.\n'
             'Independent order per condition. Same neuron cohorts and local lags as before; no timing-cluster or anatomical ordering.\n'
             '5-min windows every 2.5 min; median |lag| >20 ms row filter. Gray = unavailable/weak. Red = neural follow; blue = neural lead.\n'
             'Triangles: ±1-s lag boundary. Dots: negative correlation. Embeddings average both cue phases and trials, including silent phases.',fontsize=10)
    fig.savefig(output/'lick_timing_ordered_by_embedding.png',dpi=180)
    plt.close(fig)
    pd.concat(ordered,ignore_index=True).to_csv(output/'embedding_heatmap_row_order.csv',index=False)
    print('Saved embedding-ordered heatmaps; retained all original filtered neuron rows.')
