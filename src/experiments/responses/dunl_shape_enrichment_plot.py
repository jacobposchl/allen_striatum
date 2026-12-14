"""Observed composition, conditional expectation, and shuffled enrichment benchmarks."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from src.experiments.responses.dunl_shape_umap import map_axes


def draw(results,summary,output,positive='D1',negative='D2',adjustment_name='region'):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    cmap = LinearSegmentedColormap.from_list('D2_to_D1',['#347eb8','#f0f0f0','#d17b31'])
    local = results['UMAP'][0]
    prefix = positive.lower()
    coordinates = local[['umap_1','umap_2']].to_numpy()
    fig,axes = plt.subplots(1,3,figsize=(14,4.7),layout='constrained',sharex=True,sharey=True)
    for ax,field,title in zip(axes[:2],[f'{prefix}_fraction',f'expected_{prefix}_fraction'],[f'Observed {positive} / {negative} composition',f'Expected from recording + {adjustment_name}']):
        points = ax.scatter(*coordinates.T,c=local[field],cmap=cmap,vmin=0,vmax=1,s=4,linewidths=0)
        map_axes(ax,title);ax.set_aspect('equal',adjustable='box')
    bar = fig.colorbar(points,ax=axes[:2],shrink=.8,pad=.015)
    bar.set_ticks([0,.5,1],labels=[f'100% {negative}','50 / 50',f'100% {positive}'])
    limit = np.ceil(local[f'excess_{prefix}_fraction'].abs().max()*20)/20
    points = axes[2].scatter(*coordinates.T,c=100*local[f'excess_{prefix}_fraction'],cmap=cmap,vmin=-100*limit,vmax=100*limit,s=4,linewidths=0)
    significant = local.familywise_p.lt(.05)
    if significant.any():
        axes[2].scatter(*coordinates[significant].T,s=10,facecolor='none',edgecolor='.15',linewidth=.4)
    map_axes(axes[2],f'Excess {positive} · {significant.sum():,} corrected locations')
    axes[2].set_aspect('equal',adjustable='box')
    fig.colorbar(points,ax=axes[2],shrink=.8,pad=.015,label='Observed − expected (percentage points)')
    fig.savefig(output/'conditional_enrichment_map.png',dpi=190);plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,(name,(_,rms,_)) in zip(axes,results.items()):
        stats = summary[summary.space.eq(name)].iloc[0]
        ax.hist(rms[1:]*100,bins=40,color='#9caeb7',edgecolor='white',linewidth=.4,label='Shuffled neuron labels')
        ax.axvline(100*rms[0],color='#d17b31',lw=2,label='Observed')
        ax.set(title=f'{name} · corrected p = {stats.holm_p:.4f}',xlabel='RMS local enrichment (percentage points)',ylabel='Number of permutations')
        ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.legend(frameon=False,fontsize=8,loc='upper left');ax.grid(axis='y',alpha=.12)
    fig.savefig(output/'enrichment_permutation_tests.png',dpi=190);plt.close(fig)
