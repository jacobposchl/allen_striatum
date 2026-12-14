"""Compact kernel, usage, and shape-space figures for the selected model."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.experiments.responses.dunl_shape_umap import landmarks, map_axes
from src.experiments.responses.dunl_kernel_occupancy_plot import CELL_COLORS, REGION_COLORS


plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': 'white'})


def draw_kernels_usage(kernels, dt, summary, shares, output):
    times = np.arange(kernels.shape[1])*dt
    fig, axes = plt.subplots(4, 2, figsize=(9, 8), sharex=True, sharey=True, layout='constrained')
    for i, (ax, kernel) in enumerate(zip(axes.flat, kernels)):
        ax.axhline(0, color='.65', lw=.6)
        ax.plot(times, kernel, color='#317b79', lw=1.8)
        ax.set(title=f'Kernel {i+1}', xlim=(0, times[-1]), xticks=np.arange(0, 2.1, .5))
        ax.grid(alpha=.12)
        if i % 2 == 0:
            ax.set_ylabel('Kernel weight')
        if i >= 6:
            ax.set_xlabel('Kernel lag (s)')
    fig.savefig(output/'kernels.png', dpi=200)
    plt.close(fig)

    ordered = summary.assign(region_order=summary.ccf_acronym.map({'CP': 0, 'ACB': 1})).sort_values(
        ['region_order', 'dominant_kernel', 'dominant_share'], ascending=[True, True, False])
    ordered[['unit_index', 'global_unit_id', 'ccf_acronym', 'label']].to_csv(output/'heatmap_neuron_order.csv', index=False)
    fig = plt.figure(figsize=(8.5, 6.3), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 5], width_ratios=[.2, 8, .25])
    ax = fig.add_subplot(grid[0, 1])
    ax.bar(np.arange(8), shares.mean(axis=0)*100, color='#577f9d')
    ax.set(ylabel='Mean usage (%)', xticks=[], xlim=(-.5, 7.5), title=f'Kernel usage across {len(summary)} neurons')
    ax.grid(axis='y', alpha=.15)
    strip = fig.add_subplot(grid[1, 0])
    codes = ordered.label.map({name: i for i, name in enumerate(CELL_COLORS)})
    strip.imshow(codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
        cmap=ListedColormap(list(CELL_COLORS.values())), vmin=0, vmax=2)
    strip.set(xticks=[], yticks=[])
    strip.spines[:].set_visible(False)
    ax = fig.add_subplot(grid[1, 1])
    image = ax.imshow(shares[ordered.unit_index]*100, aspect='auto', interpolation='nearest',
        cmap='magma', vmin=0, vmax=100)
    cp = ordered.ccf_acronym.eq('CP').sum()
    ax.axhline(cp-.5, color='white', lw=1)
    ax.set(xticks=np.arange(8), xticklabels=np.arange(1, 9), xlabel='Kernel',
        yticks=[(cp-1)/2, (cp+len(summary)-1)/2], yticklabels=[f'CP\n{cp} neurons', f'ACB\n{len(summary)-cp} neurons'])
    ax.tick_params(length=0)
    fig.colorbar(image, cax=fig.add_subplot(grid[1, 2]), label='Within-neuron usage (%)')
    handles = [Line2D([], [], marker='s', ls='', color=color, label='Untagged' if label == 'Unlabeled' else label)
               for label, color in CELL_COLORS.items()]
    fig.legend(handles=handles, loc='outside upper center', frameon=False, ncol=3)
    fig.savefig(output/'neuron_kernel_usage.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(9, 8), sharex=True, layout='constrained')
    for i, ax in enumerate(axes.flat):
        values = shares[:, i]*100
        ax.hist(values, bins=np.linspace(0, 100, 26), color='#577f9d', edgecolor='white', lw=.4)
        ax.axvline(np.median(values), color='#333333', ls='--', lw=1)
        ax.set(title=f'Kernel {i+1} · median {np.median(values):.1f}%', xlim=(0, 100), xticks=np.arange(0, 101, 20))
        ax.grid(axis='y', alpha=.12)
        if i % 2 == 0:
            ax.set_ylabel('Number of neurons')
        if i >= 6:
            ax.set_xlabel('Within-neuron kernel usage (%)')
    fig.savefig(output/'kernel_usage_distributions.png', dpi=200)
    plt.close(fig)


def draw_shapes(table, curves, times, variance, output):
    embedding = table[['umap_1', 'umap_2']].to_numpy()
    contrast = table.early_minus_late.to_numpy()
    limit = np.quantile(np.abs(contrast), .98)
    options = dict(c=contrast, cmap='coolwarm', vmin=-limit, vmax=limit, s=3, alpha=.65, linewidths=0)
    anchors = landmarks(embedding, 8)
    neighbors = NearestNeighbors(n_neighbors=100).fit(embedding).kneighbors(embedding[anchors], return_distance=False)
    fig = plt.figure(figsize=(12, 7), layout='constrained')
    grid = fig.add_gridspec(1, 2, width_ratios=[1.3, 1])
    ax = fig.add_subplot(grid[0])
    points = ax.scatter(*embedding.T, **options)
    map_axes(ax, f'Response shape space · {len(table):,} neuron-trials')
    fig.colorbar(points, ax=ax, shrink=.65, label='Early − late response')
    inner = grid[1].subgridspec(4, 2)
    limits = np.quantile(curves[neighbors], [.1, .9], axis=1)
    ymin, ymax = limits.min()-.15, limits.max()+.15
    profiles = []
    for i, (anchor, rows) in enumerate(zip(anchors, neighbors)):
        letter = chr(65+i)
        ax.scatter(*embedding[anchor], s=140, facecolor='white', edgecolor='.2', lw=.8, zorder=5)
        ax.text(*embedding[anchor], letter, ha='center', va='center', fontsize=9, zorder=6)
        profile = fig.add_subplot(inner[i//2, i%2])
        mean = curves[rows].mean(axis=0)
        profile.fill_between(times, *np.quantile(curves[rows], [.1, .9], axis=0), color='#577f9d', alpha=.2)
        profile.plot(times, mean, color='#365d70', lw=1.5)
        profile.axvline(0, color='.5', ls=':', lw=.7)
        profile.axhline(0, color='.7', lw=.5)
        profile.set(title=letter, xlim=(times[0], times[-1]), ylim=(ymin, ymax), xticks=[0, 2, 4])
        profile.grid(alpha=.12)
        if i % 2 == 0:
            profile.set_ylabel('Normalized rate')
        if i >= 6:
            profile.set_xlabel('Time from go cue (s)')
        else:
            profile.tick_params(labelbottom=False)
        profiles.extend(dict(neighborhood=letter, time_s=float(t), mean_response=float(v)) for t, v in zip(times, mean))
    pd.DataFrame(profiles).to_csv(output/'shape_neighborhood_curves.csv', index=False)
    fig.savefig(output/'response_shape_umap.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    order = np.random.default_rng(42).permutation(len(table))
    for ax, field, colors, title in [(axes[0], 'ccf_acronym', REGION_COLORS, 'Brain region'),
                                     (axes[1], 'label', CELL_COLORS, 'Cell type')]:
        ax.scatter(*embedding[order].T, c=[colors[value] for value in table[field].to_numpy()[order]],
            s=3, alpha=.5, linewidths=0)
        if field == 'label':
            for label in ['D1', 'D2']:
                keep = table.label.eq(label).to_numpy()
                ax.scatter(*embedding[keep].T, color=colors[label], s=3, alpha=.55, linewidths=0)
        for label, color in colors.items():
            ax.scatter([], [], color=color, s=15, label='Untagged' if label == 'Unlabeled' else label)
        map_axes(ax, title)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center')
    axes[2].scatter(table.pc1, table.pc2, **options)
    map_axes(axes[2], 'Linear projection of the same shapes')
    axes[2].set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})')
    fig.savefig(output/'shape_metadata_and_pca.png', dpi=200)
    plt.close(fig)
