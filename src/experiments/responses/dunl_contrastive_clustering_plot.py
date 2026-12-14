"""Graph communities displayed on existing maps, with held-out response profiles."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.io import resolve


def plot_results(coordinates, assignments, normalized, cfg):
    output = resolve(cfg.output)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlesize': 11, 'figure.dpi': 140, 'savefig.dpi': 180})
    colors = plt.get_cmap('tab10').colors
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), layout='constrained')
    for axis, representation, coordinate in zip(axes, ['contrastive', 'DUNL'], ['learned', 'direct']):
        labels = assignments[representation+'_cluster'].to_numpy()
        xy = coordinates[[coordinate+'_x', coordinate+'_y']].to_numpy()
        for cluster in np.unique(labels):
            group = labels == cluster
            color = colors[(cluster-1) % len(colors)]
            axis.scatter(xy[group, 0], xy[group, 1], s=11, color=color, linewidths=0, alpha=.8)
            center = np.median(xy[group], axis=0)
            axis.text(*center, str(cluster), fontsize=11, weight='bold', ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=.15', facecolor='white', edgecolor='none', alpha=.9))
        name = 'Contrastive encoder' if representation == 'contrastive' else 'Original DUNL features'
        axis.set(title=f'{name} · {len(np.unique(labels))} communities', xlabel='UMAP 1', ylabel='UMAP 2',
            xticks=[], yticks=[])
    fig.savefig(output/'knn_communities.png')
    plt.close(fig)

    for representation in ['contrastive', 'DUNL']:
        labels = assignments[representation+'_cluster'].to_numpy()
        clusters = np.unique(labels)
        columns = 4 if len(clusters) % 4 == 0 else 3
        rows = int(np.ceil(len(clusters)/columns))
        times = cfg.window_s[0]+(np.arange(110)+.5)*cfg.bin_size_s
        fig, axes = plt.subplots(rows, columns, figsize=(2.8*columns, 2.35*rows),
            squeeze=False, layout='constrained', sharex=True, sharey=True)
        for axis, cluster in zip(axes.flat, clusters):
            group = labels == cluster
            traces = normalized[group].mean(0)
            for condition, (label, color, line) in enumerate([('Omit L', '#666666', '-'),
                    ('Omit R', '#666666', '--'), ('Reward L', '#cb8137', '-'), ('Reward R', '#cb8137', '--')]):
                axis.plot(times, traces[condition], color=color, ls=line, lw=1.5, label=label)
            axis.axvline(0, color='#999999', lw=.8, ls=':')
            axis.axhline(0, color='#bbbbbb', lw=.6)
            axis.set_title(f'Group {cluster} · n = {group.sum()}', color=colors[(cluster-1) % len(colors)])
            axis.set_xticks([0, 1, 2, 3, 4, 5])
            axis.grid(axis='y', alpha=.12)
        for axis in list(axes.flat)[len(clusters):]:
            axis.set_visible(False)
        for axis in axes[-1]:
            axis.set_xlabel('Time from go cue (s)')
        for axis in axes[:, 0]:
            axis.set_ylabel('Normalized firing response')
        axes.flat[0].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(output/f'{representation}_heldout_shapes.png')
        plt.close(fig)

    column = 'contrastive_cluster'
    clusters = np.sort(assignments[column].unique())
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), layout='constrained', sharey=True)
    settings = [('brain_region', ['CP', 'ACB'], ['#409b8f', '#a967a8'], 'Region'),
        ('label', ['D1', 'D2', 'Unlabeled'], ['#e78a32', '#3979b9', '#b0b0b0'], 'Cell type'),
        ('animal', sorted(assignments.animal.unique()), ['#4078a5', '#d49139', '#6c9e5a', '#b0638c'], 'Animal'),
        ('decoder_label', ['sua', 'mua'], ['#3f657d', '#b3c3cd'], 'Unit sorting')]
    for axis, (field, groups, palette, title) in zip(axes, settings):
        fractions = pd.crosstab(assignments[column], assignments[field], normalize='index').reindex(
            index=clusters, columns=groups, fill_value=0)
        left = np.zeros(len(clusters))
        for group, color in zip(groups, palette):
            values = fractions[group].to_numpy()*100
            axis.barh(np.arange(len(clusters)), values, left=left, color=color, height=.7,
                label=str(group).upper() if field == 'decoder_label' else str(group))
            left += values
        axis.set(xlim=(0, 100), xticks=[0, 50, 100], xlabel='Units (%)', title=title)
        axis.legend(frameon=False, fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1.07),
            ncol=2 if len(groups) > 2 else len(groups))
    sizes = assignments.groupby(column).size()
    axes[0].set_yticks(np.arange(len(clusters)), [f'{c}  (n={sizes[c]})' for c in clusters])
    axes[0].set_ylabel('Contrastive graph community')
    axes[0].invert_yaxis()
    fig.savefig(output/'cluster_composition.png')
    plt.close(fig)
