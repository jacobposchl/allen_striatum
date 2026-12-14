"""Figures separating projected gaps, original-state geometry, and measured covariates."""
import numpy as np
from scipy.spatial import procrustes


def plot_results(table, maps, specifications, pcas, pca_coords, topology, nulls, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    minutes = table.goCue_start_time.to_numpy()/60
    def draw(axis, coordinates, colors, title, cmap='viridis'):
        image = axis.scatter(coordinates[:,0], coordinates[:,1], c=colors, cmap=cmap,
                             s=11, alpha=.85, linewidths=0)
        axis.set(title=title, aspect='equal', xticks=[], yticks=[])
        axis.spines[['top','right','bottom','left']].set_visible(False)
        return image

    fig, axes = plt.subplots(3, 3, figsize=(14, 12), constrained_layout=True)
    for axis, spec in zip(axes.flat, specifications):
        _, aligned, _ = procrustes(maps['original'], maps[spec['name']])
        title = ('Saved original' if spec['name']=='original' else spec['name'].replace('_',' '))
        im = draw(axis, aligned, minutes, f'{title}\nneighbors={spec["neighbors"]}, min_dist={spec["min_dist"]}, seed={spec["seed"]}')
    fig.colorbar(im, ax=axes, shrink=.5, label='Cue time within recording (minutes)', pad=.015)
    fig.suptitle('December 10 · same 523 trial vectors under different UMAP settings\n'
                 'Maps aligned by rotation/reflection and uniform scale for viewing; colors identify the same trials', fontsize=15)
    fig.savefig(output/'umap_sensitivity.png',dpi=180,facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1,3,figsize=(14,5.5),constrained_layout=True)
    for axis, name, title in zip(axes, ['original','seed_2','min_dist_06'],
                                 ['Saved original: seed 0, min_dist=0.1',
                                  'Same settings, different seed (2)',
                                  'Same seed, larger min_dist (0.6)']):
        _, aligned, _ = procrustes(maps['original'],maps[name])
        im=draw(axis,aligned,minutes,title)
    fig.colorbar(im,ax=axes,shrink=.7,label='Cue time in recording (minutes)',pad=.015)
    fig.suptitle('Broad arrangement repeats; visible gap sizes depend on the projection\n'
                 'Same 523 trial vectors; rotation/reflection and uniform scale aligned for viewing',fontsize=14)
    fig.savefig(output/'geometry_summary.png',dpi=180,facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2,3,figsize=(15,9),constrained_layout=True)
    for column,(name,label) in enumerate([('combined','Pre + post (64D)'),('pre','Pre-cue only (32D)'),('post','Post-cue only (32D)')]):
        im=draw(axes[0,column],maps['original' if name=='combined' else name],minutes,f'{label} · UMAP')
        explained=pcas[name].explained_variance_ratio_[:2].sum()
        draw(axes[1,column],pca_coords[name][:,:2],minutes,f'{label} · linear PCA\nPC1 + PC2 explain {explained:.1%} of variance')
        axes[1,column].set(xlabel='PC1',ylabel='PC2')
    fig.colorbar(im,ax=axes,shrink=.55,label='Cue time within recording (minutes)',pad=.015)
    fig.suptitle('Separating the pre-cue and post-cue representations\n'
                 'All panels use the same trials; each UMAP is fitted independently, with 30 neighbors and min_dist=0.1',fontsize=15)
    fig.savefig(output/'representation_comparison.png',dpi=180,facecolor='white')
    plt.close(fig)

    covariates=[('goCue_start_time','Time in recording','Minutes',60),
                ('pre_cue_rate_hz','Pre-cue mean firing rate','Hz/unit',1),
                ('post_cue_rate_hz','Post-cue mean firing rate','Hz/unit',1),
                ('response_latency_s','Response latency','Seconds after cue',1),
                ('pre_licks','Pre-cue licking','Licks in preceding second',1),
                ('post_licks','Post-cue licking','Licks in following second',1)]
    fig,axes=plt.subplots(2,3,figsize=(15,10),constrained_layout=True)
    for axis,(column,title,label,scale) in zip(axes.flat,covariates):
        im=draw(axis,maps['original'],table[column]/scale,title)
        if table[column].nunique() == 1:
            value = float(table[column].iloc[0]/scale)
            im.set_clim(value, value+1)
            axis.set_title(f'{title} (all trials: {value:g})')
            fig.colorbar(im,ax=axis,orientation='horizontal',shrink=.8,pad=.025,label=label,ticks=[value])
        else:
            fig.colorbar(im,ax=axis,orientation='horizontal',shrink=.8,pad=.025,label=label)
    fig.suptitle('What varies across the saved December 10 UMAP?\n'
                 'Exact original coordinates; full color ranges, no clipping',fontsize=15)
    fig.savefig(output/'geometry_covariates.png',dpi=180,facecolor='white')
    plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    for axis,(name,label) in zip(axes,[('combined','Combined 64D states'),('pre','Pre-cue 32D states'),('post','Post-cue 32D states')]):
        subset=nulls.loc[nulls.representation.eq(name)]
        for reference,color in [('covariance_gaussian','#759db7'),('independent_pc_shuffle','#b6a0c8')]:
            values=subset.loc[subset.reference.eq(reference),'longest_lifetime']
            if len(values):
                axis.hist(values,bins=16,alpha=.65,color=color,label=f'{reference.replace("_"," ")} (n={len(values)})')
        observed=float(topology.loc[topology.representation.eq(name),'longest_lifetime'].iloc[0])
        axis.axvline(observed,color='#b84b35',linewidth=2,label=f'Observed: {observed:.3f}')
        axis.set(title=label,xlabel='Longest loop persistence / median pair distance',ylabel='Reference replicates')
        axis.legend(fontsize=8,frameon=False)
        axis.spines[['top','right']].set_visible(False)
    fig.suptitle('Are original-space loops unusual for a point cloud with similar low-dimensional spread?\n'
                 'Vietoris–Rips H1 on normalized-state distances; references are exploratory, not biological significance tests',fontsize=13)
    fig.savefig(output/'topology_reference_checks.png',dpi=180,facecolor='white')
    plt.close(fig)
