"""Figures for response motifs, held-out approximation, and graph agreement."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#a4a9ad', 'axes.linewidth': .6,
                         'text.color': '#343c40', 'axes.labelcolor': '#343c40'})


def colors(count):
    if count <= 10:
        return plt.get_cmap('tab10')(np.arange(count))
    if count <= 20:
        return plt.get_cmap('tab20')(np.arange(count))
    return plt.get_cmap('turbo')(np.linspace(.04, .96, count))


def draw_profiles(features, labels, times, cfg, path):
    style()
    count = len(np.unique(labels))
    columns = min(4, count) if count != 6 else 3
    rows = int(np.ceil(count/columns))
    fig = plt.figure(figsize=(3.35 * columns + .4, 3.1 * rows + .4))
    grid = fig.add_gridspec(rows, columns, left=.065, right=.92, bottom=.09,
                           top=.91, wspace=.24, hspace=.42)
    palette = colors(count)
    rng = np.random.default_rng(cfg.seed + count)
    panels, lower, upper = [], 0., 0.
    for group in range(count):
        inner = grid[group // columns, group % columns].subgridspec(2, 1, height_ratios=[1.65, 1], hspace=.08)
        ax = fig.add_subplot(inner[0])
        examples = fig.add_subplot(inner[1], sharex=ax)
        data = features[labels == group] * np.sqrt(features.shape[1])
        chosen = rng.choice(len(data), min(len(data), cfg.figure.examples_per_group), replace=False)
        low, high = np.quantile(data, [.1, .9], axis=0)
        lower, upper = min(lower, float(low.min())), max(upper, float(high.max()))
        panels.append(ax)
        ax.fill_between(times, low, high, color=palette[group], alpha=.16, linewidth=0)
        ax.plot(times, data.mean(axis=0), color=palette[group], linewidth=2.3)
        ax.axhline(0, color='#8b9195', linewidth=.55, zorder=0)
        ax.axvline(0, color='#abb0b3', linewidth=.7, linestyle=':', zorder=0)
        ax.set_title(f'{group + 1}   ·   {len(data)/len(features):.1%}', loc='left', color=palette[group], fontsize=12)
        ax.set(xlim=(-.5, 5), xticks=[0, 1, 2, 3, 4, 5])
        ax.tick_params(length=3, width=.6, labelsize=10, labelbottom=False)
        limit = cfg.figure.example_color_limit
        image = examples.imshow(data[chosen], aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                                extent=[-.5, 5, len(chosen) + .5, .5], interpolation='nearest')
        examples.axvline(0, color='#777f85', linewidth=.65, linestyle=':')
        examples.set(yticks=[1, len(chosen)], xticks=[0, 1, 2, 3, 4, 5])
        examples.tick_params(length=2, width=.5, labelsize=9)
        for spine in examples.spines.values():
            spine.set_visible(False)
        if group // columns == rows - 1:
            examples.set_xlabel('Time from go cue (s)')
        if group % columns == 0:
            ax.set_ylabel('Normalized response')
            examples.set_ylabel('Trial', fontsize=10)
    margin = (upper - lower) * .06
    for ax in panels:
        ax.set_ylim(lower - margin, upper + margin)
    fig.legend(handles=[Line2D([], [], color='#38454b', linewidth=2, label='Mean'),
                        Patch(facecolor='#aab4b9', alpha=.5, label='Middle 80%')],
               loc='upper center', bbox_to_anchor=(.5, .995), ncol=2, frameon=False,
               handlelength=1.4, columnspacing=1.6)
    color_ax = fig.add_axes([.945, .25, .012, .4])
    bar = fig.colorbar(image, cax=color_ax, ticks=[-limit, 0, limit], extend='both')
    bar.set_label('Individual trial response', fontsize=10)
    bar.ax.tick_params(labelsize=9, length=2)
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def draw_resolution_overview(centers, times, cfg, output):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
    limit = max(np.abs(value).max() * np.sqrt(len(times)) for value in centers.values())
    for ax, (count, means) in zip(axes.flat, centers.items()):
        image = ax.imshow(means * np.sqrt(len(times)), aspect='auto', cmap='RdBu_r',
                          vmin=-limit, vmax=limit, extent=[-.5, 5, count + .5, .5])
        ax.axvline(0, color='#7a8389', linewidth=.6, linestyle=':')
        ax.set(title=f'{count} groups', xlabel='Time from go cue (s)',
               ylabel='Group', yticks=np.arange(1, count + 1), xticks=[0, 1, 2, 3, 4, 5])
        ax.tick_params(labelsize=10, length=2, width=.5)
    fig.colorbar(image, ax=axes, fraction=.025, pad=.025, label='Mean normalized response')
    fig.savefig(output/'ward_resolution_overview.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def draw_validation(scores, stability, cfg, output):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8), constrained_layout=True)
    for split, color in [('validation', '#bd9446'), ('test', '#39799b')]:
        grouped = scores[scores.split == split].groupby('groups').explained_shape_variance
        mean, low, high = grouped.mean() * 100, grouped.quantile(.05) * 100, grouped.quantile(.95) * 100
        axes[0].plot(mean.index, mean, 'o-', color=color, markersize=4, label=split.capitalize())
        axes[0].fill_between(mean.index, low, high, color=color, alpha=.15, linewidth=0)
    axes[0].set(ylabel='Held-out shape variance explained (%)', title='Added detail on separate trial blocks')
    axes[0].legend(frameon=False, fontsize=10)
    for ax, column, title, ylabel in [
        (axes[1], 'matched_mean_curve_correlation', 'Do the mean shapes recur?', 'Matched mean-curve correlation'),
        (axes[2], 'heldout_assignment_ari', 'Do individual assignments recur?', 'Adjusted Rand index')]:
        grouped = stability.groupby('groups')[column]
        mean, low, high = grouped.median(), grouped.quantile(.05), grouped.quantile(.95)
        ax.plot(mean.index, mean, 'o-', color='#6c608b', markersize=4)
        ax.fill_between(mean.index, low, high, color='#6c608b', alpha=.15, linewidth=0)
        ax.set(title=title, ylabel=ylabel, ylim=(0, 1.02))
    for ax in axes:
        ax.set(xlabel='Number of Ward groups', xticks=list(cfg.group_counts))
        ax.grid(axis='y', color='#e5e8ea', linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=.6)
    fig.savefig(output/'ward_validation.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def map_panel(ax, coordinates, sample_rows, labels, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sample_rows))
    points = coordinates[sample_rows]
    palette = colors(len(np.unique(labels)))
    ax.scatter(*coordinates.T, s=.08, color='#d4d8da', alpha=.12, linewidths=0, rasterized=True)
    ax.scatter(*points[order].T, s=1.5, c=palette[labels[order]], alpha=.65, linewidths=0, rasterized=True)
    for group in np.unique(labels):
        center = np.median(points[labels == group], axis=0)
        ax.text(*center, str(group + 1), fontsize=9, ha='center', va='center', color=palette[group],
                bbox=dict(boxstyle='circle,pad=.17', fc='white', ec='#d0d4d6', lw=.4, alpha=.94))
    ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_umap(coordinates, sample_rows, labels, leiden, cfg, output):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 8), constrained_layout=True)
    for ax, (count, groups) in zip(axes.flat, labels.items()):
        map_panel(ax, coordinates, sample_rows, groups, cfg.seed)
        ax.set_title(f'Ward · {count} groups')
    fig.savefig(output/'ward_umap_resolutions.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    comparison_count = len(np.unique(leiden))
    if comparison_count not in labels:
        comparison_count = cfg.display_groups
    map_panel(axes[0], coordinates, sample_rows, labels[comparison_count], cfg.seed)
    map_panel(axes[1], coordinates, sample_rows, leiden, cfg.seed)
    axes[0].set_title(f'Ward · {comparison_count} groups')
    axes[1].set_title(f'Leiden · {len(np.unique(leiden))} groups')
    fig.savefig(output/'ward_leiden_umap.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def draw_leiden(ward, leiden, scores, cfg, output):
    style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), constrained_layout=True)
    selected = scores[scores.neighbors == cfg.leiden.primary_neighbors]
    for seed, group in selected.groupby('seed'):
        axes[0].plot(group.resolution, group.groups, 'o-', linewidth=1.3, markersize=4,
                     alpha=.8, label=f'Seed {seed}')
    axes[0].set(xlabel='Leiden resolution', ylabel='Number of groups', title='Graph partitions at different resolutions')
    axes[0].legend(frameon=False, fontsize=9)
    for k, group in scores.groupby('neighbors'):
        axes[1].scatter(group.groups, group.ward_matched_count_ari, s=23, alpha=.65, label=f'{k} neighbors')
    axes[1].set(xlabel='Number of Leiden groups', ylabel='Adjusted Rand index', ylim=(0, 1),
                title='Agreement with Ward at the same count')
    axes[1].legend(frameon=False, fontsize=9)
    contingency = pd.crosstab(ward + 1, leiden + 1).to_numpy()
    fraction = contingency / contingency.sum(axis=1, keepdims=True)
    image = axes[2].imshow(fraction, aspect='auto', cmap='Blues', vmin=0, vmax=1)
    axes[2].set(xlabel='Leiden group', ylabel='Ward group', title='Membership overlap',
                xticks=np.arange(fraction.shape[1]), xticklabels=np.arange(1, fraction.shape[1] + 1),
                yticks=np.arange(fraction.shape[0]), yticklabels=np.arange(1, fraction.shape[0] + 1))
    fig.colorbar(image, ax=axes[2], fraction=.045, pad=.03, label='Fraction of Ward group')
    for ax in axes[:2]:
        ax.grid(axis='y', color='#e5e8ea', linewidth=.6)
        ax.set_axisbelow(True)
    fig.savefig(output/'ward_leiden_agreement.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)
