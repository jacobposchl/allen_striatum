"""Compact PNG figures for the DUNL hybrid contrastive pilot."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.io import resolve


COLORS = {'contrastive': '#7851a9', 'DUNL': '#30827e', 'background': '#8a8a8a',
    'random': '#a9a9a9', 'behavior': '#c08637', 'hybrid': '#7851a9', 'neural': '#30827e'}


def style():
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 140, 'savefig.dpi': 180, 'axes.titlesize': 11, 'axes.labelsize': 10})


def plot_results(history, audit, functional, identity, coordinates, profiles, cfg):
    style()
    output = resolve(cfg.output)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), layout='constrained')
    for column, label, color in [('train', 'Training', '#666666'), ('validation', 'Validation', '#7851a9')]:
        axes[0].plot(history.epoch, history[column+'_loss'], '.-', label=label, color=color)
        axes[1].plot(history.epoch, 100*history[column+'_accuracy'], '.-', color=color)
    axes[0].set(xlabel='Epoch', ylabel='Contrastive loss', title='Training')
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(xlabel='Epoch', ylabel='Same-neuron retrieval (%)', title='Identity retrieval')
    modes = ['full', 'without_background', 'without_codes', 'background_only']
    values = identity.groupby('mode').accuracy.mean().reindex(modes)*100
    axes[2].barh(np.arange(4), values, color=['#7851a9', '#30827e', '#999999', '#bbbbbb'])
    axes[2].set(yticks=np.arange(4), yticklabels=['All inputs', 'No background', 'No kernel codes', 'Background only'],
        xlabel='Same-neuron retrieval (%)', title='Test input ablations', xlim=(0, 105))
    axes[2].invert_yaxis()
    for i, value in enumerate(values):
        axes[2].text(value+1, i, f'{value:.1f}', va='center', fontsize=9)
    for axis in axes[:2]:
        axis.set_xticks([0, 2, 4, 6, 8, 10])
        axis.grid(axis='y', alpha=.15)
    fig.savefig(output/'training_validation.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout='constrained')
    test = audit[audit.split.eq('test')]
    unit = test.pivot(index='unit_index', columns='method', values='mse')
    animal = test.groupby(['animal', 'method']).mse.mean().unstack()
    methods = ['random', 'behavior', 'hybrid', 'neural']
    for i, method in enumerate(methods):
        score = 100*(unit.behavior.mean()-unit[method].mean())/unit.behavior.mean()
        axes[0].bar(i, score, color=COLORS[method], width=.6)
        by_animal = 100*(animal.behavior-animal[method])/animal.behavior
        axes[0].scatter(i+np.linspace(-.13, .13, len(by_animal)), by_animal, color='#333333', s=14, zorder=3)
    axes[0].set(xticks=range(4), xticklabels=['Random', 'Behavior', 'Hybrid', 'Neural'],
        ylabel='Error reduction vs behavior (%)', title='Trial matching: excluded neurons')
    axes[0].axhline(0, color='#555555', lw=.7)
    for scope, marker, offset, label in [('all_recordings', 'o', -.1, 'Any other neuron'),
            ('other_recordings', 's', .1, 'Other recordings only')]:
        table = functional[functional.scope.eq(scope)].pivot(index='unit_index', columns='method', values='mse')
        for i, method in enumerate(['background', 'DUNL', 'contrastive']):
            value = 100*(table.background.mean()-table[method].mean())/table.background.mean()
            axes[1].scatter(i+offset, value, marker=marker, s=55, color=COLORS[method],
                label=label if i == 0 else None)
    axes[1].set(xticks=range(3), xticklabels=['Background', 'DUNL', 'Contrastive'],
        ylabel='Error reduction vs background neighbors (%)', title='Predict held-out response with 10 neighbors')
    axes[1].axhline(0, color='#555555', lw=.7)
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis='y', alpha=.15)
    fig.savefig(output/'heldout_checks.png')
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.1), layout='constrained')
    groupings = [('region', {'CP': '#409b8f', 'ACB': '#a967a8'}),
        ('cell_type', {'D1': '#e78a32', 'D2': '#3979b9', 'Untagged': '#b0b0b0'}),
        ('animal', None)]
    # Existing metadata uses broad_region and tag in some datasets; resolve explicitly.
    region_column = 'region' if 'region' in coordinates else 'brain_region'
    cell_column = 'cell_type' if 'cell_type' in coordinates else 'label'
    for row, (representation, row_title) in enumerate([('direct', 'DUNL features'), ('learned', 'Contrastive embedding')]):
        x, y = coordinates[representation+'_x'], coordinates[representation+'_y']
        for col, (kind, palette) in enumerate(groupings):
            axis = axes[row, col]
            column = region_column if kind == 'region' else cell_column if kind == 'cell_type' else 'animal'
            groups = coordinates[column].fillna('Untagged').astype(str)
            names = sorted(groups.unique())
            if palette is None:
                palette = dict(zip(names, ['#4078a5', '#d49139', '#6c9e5a', '#b0638c']))
            for name in names:
                chosen = groups.eq(name)
                axis.scatter(x[chosen], y[chosen], s=9, color=palette.get(name, '#b0b0b0'),
                    alpha=.7, linewidths=0, label=name, rasterized=True)
            axis.set_title({'region': 'Region', 'cell_type': 'Cell type', 'animal': 'Animal'}[kind])
            axis.set(xticks=[], yticks=[], xlabel='UMAP 1')
            if col == 0:
                axis.set_ylabel(row_title+'\nUMAP 2')
            axis.legend(frameon=False, markerscale=2, fontsize=8, loc='best')
    fig.savefig(output/'neuron_embedding.png')
    plt.close(fig)

    # Show response examples near map anchors without declaring discrete clusters.
    from scipy.spatial.distance import cdist
    xy = coordinates[['learned_x', 'learned_y']].to_numpy()
    selected = [int(np.argmin(np.linalg.norm(xy-np.median(xy, axis=0), axis=1)))]
    for _ in range(7):
        selected.append(int(np.argmax(cdist(xy, xy[selected]).min(1))))
    fig = plt.figure(figsize=(12, 4.7), layout='constrained')
    grid = fig.add_gridspec(2, 5, width_ratios=[1.6, 1, 1, 1, 1])
    map_axis = fig.add_subplot(grid[:, 0])
    map_axis.scatter(xy[:, 0], xy[:, 1], s=7, color='#b5b5b5', linewidths=0)
    for i, index in enumerate(selected):
        map_axis.scatter(*xy[index], s=35, color='#7851a9')
        map_axis.annotate(chr(65+i), xy[index], xytext=(4, 3), textcoords='offset points', fontsize=10)
    map_axis.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2', title='Example neighborhoods')
    axes = [fig.add_subplot(grid[i//4, i%4+1]) for i in range(8)]
    times = np.arange(110)*cfg.bin_size_s+cfg.window_s[0]+cfg.bin_size_s/2
    nearest = profiles['train_smooth']
    for i, (axis, index) in enumerate(zip(axes, selected)):
        ids = np.argsort(cdist(xy[index:index+1], xy)[0])[:20]
        traces = nearest[ids]/cfg.bin_size_s
        for condition, (label, color, line) in enumerate([('Omit L', '#777777', '-'),
                ('Omit R', '#777777', '--'), ('Reward L', '#b66e2d', '-'), ('Reward R', '#b66e2d', '--')]):
            axis.plot(times, traces[:, condition].mean(0), color=color, ls=line, lw=1.3, label=label)
        axis.axvline(0, color='#888888', ls=':', lw=.8)
        axis.set_title(f'{chr(65+i)} · 20 nearby units')
        axis.set_xticks([0, 2, 4])
        if i >= 4:
            axis.set_xlabel('Time from go cue (s)')
        if i % 4 == 0:
            axis.set_ylabel('Firing rate (Hz)')
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(output/'neighborhood_response_examples.png')
    plt.close(fig)
    pd.DataFrame({'example': list('ABCDEFGH'), 'unit_index': selected,
        'UMAP_x': xy[selected, 0], 'UMAP_y': xy[selected, 1]}).to_csv(output/'map_example_anchors.csv', index=False)
