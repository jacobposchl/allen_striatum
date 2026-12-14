"""Consistent-color checkpoint UMAP panels and original-space agreement matrices."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.data.io import resolve
from src.experiments.responses.dunl_contrastive_plot import style


def map_grid(coordinates, summary, cfg, fixed_colors):
    epochs = list(cfg.epochs)
    column = 'reference_cluster' if fixed_colors else 'matched_cluster'
    n_clusters = int(coordinates[column].max())
    palette = list(plt.get_cmap('tab10').colors) if n_clusters <= 10 else list(plt.get_cmap('tab20').colors)
    fig, axes = plt.subplots(int(np.ceil(len(epochs)/3)), 3, figsize=(11, 5.4), squeeze=False)
    all_xy = coordinates[['umap_x', 'umap_y']].to_numpy()
    low, high = all_xy.min(0), all_xy.max(0)
    padding = (high-low)*.06
    for axis, epoch in zip(axes.flat, epochs):
        group = coordinates[coordinates.epoch.eq(epoch)]
        # Same order in every panel prevents metadata-dependent overplotting.
        group = group.iloc[np.random.default_rng(cfg.seed).permutation(len(group))]
        colors = [palette[int(label)-1] for label in group[column]]
        axis.scatter(group.umap_x, group.umap_y, c=colors, s=13, alpha=.85, linewidths=0)
        if not fixed_colors:
            for label, members in group.groupby(column):
                point = members[['umap_x', 'umap_y']].median().to_numpy()
                axis.text(*point, str(label), ha='center', va='center', fontsize=8, color='#333333',
                    bbox=dict(boxstyle='round,pad=.13', facecolor='white', edgecolor='none', alpha=.85))
        count = int(summary.loc[summary.epoch.eq(epoch), 'clusters'].iloc[0])
        title = f'Epoch {epoch}' if fixed_colors else f'Epoch {epoch} · {count} groups'
        axis.set(title=title, xticks=[], yticks=[],
            xlim=(low[0]-padding[0], high[0]+padding[0]),
            ylim=(low[1]-padding[1], high[1]+padding[1]))
        axis.set_aspect('equal')
        for spine in axis.spines.values():
            spine.set_visible(False)
    for axis in list(axes.flat)[len(epochs):]:
        axis.set_visible(False)
    title = f'UMAP across training · colors fixed to epoch {cfg.reference_epoch}' if fixed_colors else 'kNN communities across training'
    fig.suptitle(title, fontsize=14, y=.99)
    handles = [Line2D([], [], marker='o', linestyle='', color=palette[i-1], markersize=5,
        label=str(i)) for i in range(1, n_clusters+1)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .953),
        ncol=min(n_clusters, 12), frameon=False, handletextpad=.3, columnspacing=1.1, fontsize=9)
    fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.87, wspace=.03, hspace=.12)
    name = 'umap_fixed_groups.png' if fixed_colors else 'knn_communities_by_epoch.png'
    fig.savefig(resolve(cfg.output)/name, bbox_inches='tight')
    plt.close(fig)


def plot_results(coordinates, summary, comparison, cfg):
    style()
    map_grid(coordinates, summary, cfg, fixed_colors=False)
    map_grid(coordinates, summary, cfg, fixed_colors=True)
    epochs = list(cfg.epochs)
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.3), layout='constrained')
    for axis, (metric, title) in zip(axes, [
            ('neighbor_retention', f'Same {cfg.clustering.neighbors} nearest neighbors (%)'),
            ('adjusted_rand', 'Community agreement (ARI)')]):
        matrix = comparison.pivot(index='first_epoch', columns='second_epoch', values=metric).loc[epochs, epochs].to_numpy()
        mesh = axis.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        for row in range(len(epochs)):
            for col in range(len(epochs)):
                value = matrix[row, col]
                label = f'{100*value:.0f}' if metric == 'neighbor_retention' else f'{value:.2f}'
                axis.text(col, row, label, ha='center', va='center', fontsize=10,
                    color='white' if value > .55 else '#333333')
        axis.set(title=title, xlabel='Epoch', ylabel='Epoch', xticks=range(len(epochs)),
            yticks=range(len(epochs)), xticklabels=epochs, yticklabels=epochs)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.colorbar(mesh, ax=axes, label='Agreement', shrink=.78, pad=.025)
    fig.savefig(resolve(cfg.output)/'knn_epoch_agreement.png')
    plt.close(fig)
