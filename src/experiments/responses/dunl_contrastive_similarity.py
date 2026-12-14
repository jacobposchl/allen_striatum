"""Ward-ordered cosine matrices and checkpoint diagnostics before projection."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from sklearn.preprocessing import StandardScaler

from src.data.io import resolve


def similarity_geometry(features):
    values = np.asarray(features).reshape(len(features), -1).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Cannot compute similarities from non-finite profiles')
    values = StandardScaler().fit_transform(values)
    lengths = np.linalg.norm(values, axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError('A neuron profile has no direction after feature standardization')
    values /= lengths[:, None]
    similarity = np.clip(values @ values.T, -1, 1)
    np.testing.assert_allclose(similarity, similarity.T, atol=1e-10)
    np.testing.assert_allclose(np.diag(similarity), 1, atol=1e-10)
    return values, similarity.astype(np.float32)


def ward_order(values):
    # Ward requires Euclidean geometry. Unit-normalized vectors give squared
    # Euclidean distance 2*(1-cosine similarity), without treating 1-cos as Euclidean.
    tree = linkage(values, method='ward', metric='euclidean', optimal_ordering=True)
    order = leaves_list(tree)
    if not np.array_equal(np.sort(order), np.arange(len(values))):
        raise ValueError('Ward ordering is not a permutation of the units')
    return tree, order


def matrix_panel(axis, similarity, order, title, same_order=False):
    image = axis.imshow(similarity[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1,
        origin='upper', interpolation='nearest', aspect='equal', rasterized=True)
    ticks = np.linspace(0, len(order)-1, 5).astype(int)
    axis.set(xticks=ticks, yticks=ticks, xticklabels=ticks+1, yticklabels=ticks+1,
        xlabel='Unit (final Ward order)' if same_order else 'Unit (Ward order)', title=title)
    axis.tick_params(labelsize=8, length=2)
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def plot_results(cfg):
    output = resolve(cfg.output)
    units = pd.read_csv(output/'units.csv')
    frames = {}
    with np.load(output/'neuron_profiles.npz') as profiles:
        np.testing.assert_array_equal(profiles['unit_index'], units.unit_index)
        frames['DUNL'] = profiles['direct']
        frames['Background'] = np.log(np.maximum(profiles['background'], 1e-5))
    for epoch in cfg.similarity.display_epochs:
        with np.load(output/'embeddings'/f'epoch_{epoch:03d}.npz') as saved:
            np.testing.assert_array_equal(saved['unit_index'], units.unit_index)
            frames[f'Epoch {epoch}'] = saved['learned']
    geometry = {name: similarity_geometry(values) for name, values in frames.items()}
    start = cfg.resolved.continuation.initial_epoch
    last = cfg.resolved.continuation.final_epoch
    names = [f'Epoch {start}', f'Epoch {last}', 'DUNL', 'Background']
    trees = {name: ward_order(geometry[name][0]) for name in names}
    final_order = trees[f'Epoch {last}'][1]
    upper = np.triu_indices(len(units), 1)
    final_similarity = geometry[f'Epoch {last}'][1][upper]
    evolution = []
    for epoch in cfg.similarity.display_epochs:
        similarity = geometry[f'Epoch {epoch}'][1][upper]
        evolution.append(dict(epoch=epoch,
            pairwise_similarity_correlation_to_final=float(np.corrcoef(similarity, final_similarity)[0, 1]),
            mean_absolute_similarity_difference_to_final=float(np.abs(similarity-final_similarity).mean())))
    pd.DataFrame(evolution).to_csv(output/'similarity_evolution.csv', index=False)
    order_rows = []
    for name in names:
        ordered = units.iloc[trees[name][1]][['unit_index', 'global_unit_id', 'animal', 'recording_file', 'brain_region', 'label']].copy()
        ordered.insert(0, 'position', np.arange(1, len(units)+1))
        ordered.insert(0, 'representation', name)
        order_rows.append(ordered)
    pd.concat(order_rows).to_csv(output/'ward_unit_order.csv', index=False)
    payload = {'unit_index': units.unit_index.to_numpy()}
    for name, (_, similarity) in geometry.items():
        payload[name.replace(' ', '_')+'_similarity'] = similarity
    for name, (tree, order) in trees.items():
        payload[name.replace(' ', '_')+'_linkage'] = tree
        payload[name.replace(' ', '_')+'_order'] = order
    np.savez_compressed(output/'ward_similarity_matrices.npz', **payload)

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlesize': 11, 'figure.dpi': 140, 'savefig.dpi': 180})
    # Fixed physical sizes keep each dendrogram aligned with its square matrix.
    fig = plt.figure(figsize=(10, 10.4))
    panel_width = .36
    panel_height = panel_width*10/10.4
    for index, name in enumerate(names):
        left = [.07, .53][index % 2]
        bottom = [.565, .085][index//2]
        tree_axis = fig.add_axes([left, bottom+panel_height+.006, panel_width, .05])
        dendrogram(trees[name][0], ax=tree_axis, no_labels=True,
            color_threshold=0, above_threshold_color='#555555', link_color_func=lambda _: '#555555')
        for collection in tree_axis.collections:
            collection.set_linewidth(.65)
        tree_axis.set_title(name+' · pre-projection' if name.startswith('Epoch') else name+' features')
        tree_axis.set(xticks=[], yticks=[])
        for spine in tree_axis.spines.values():
            spine.set_visible(False)
        axis = fig.add_axes([left, bottom, panel_width, panel_height])
        image = matrix_panel(axis, geometry[name][1], trees[name][1], '')
        if index % 2 == 0:
            axis.set_ylabel('Unit (Ward order)')
    color_axis = fig.add_axes([.925, .25, .018, .5])
    fig.colorbar(image, cax=color_axis, label='Cosine similarity', ticks=[-1, -.5, 0, .5, 1])
    fig.savefig(output/'ward_similarity_comparison.png', bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    epochs = list(cfg.similarity.display_epochs)
    columns = min(3, len(epochs))
    rows = int(np.ceil(len(epochs)/columns))
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3.45*columns, 3.25*rows), layout='constrained')
    for index, (axis, epoch) in enumerate(zip(axes.flat, epochs)):
        image = matrix_panel(axis, geometry[f'Epoch {epoch}'][1], final_order, f'Epoch {epoch}', same_order=True)
        if index % columns == 0:
            axis.set_ylabel('Unit (final Ward order)')
    for axis in list(axes.flat)[len(epochs):]:
        axis.set_visible(False)
    fig.colorbar(image, ax=list(axes.flat)[:len(epochs)], shrink=.8, pad=.02,
        label='Cosine similarity', ticks=[-1, -.5, 0, .5, 1])
    fig.savefig(output/'ward_similarity_training.png')
    plt.close(fig)

    history = pd.read_csv(output/'training_history.csv')
    checkpoints = pd.read_csv(output/'checkpoint_validation.csv')
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), layout='constrained')
    axes[0].plot(history.epoch, history.train_loss, color='#888888', label='Training')
    axes[0].plot(history.epoch, history.validation_loss, color='#7851a9', label='Validation')
    axes[0].scatter(checkpoints.epoch, checkpoints.validation_loss, color='#7851a9', s=15)
    axes[0].set(xlabel='Epoch', ylabel='Contrastive loss')
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(checkpoints.epoch, 100*checkpoints.validation_identity_accuracy, 'o-',
        color='#7851a9', ms=3, label='All inputs')
    axes[1].plot(checkpoints.epoch, 100*checkpoints.validation_without_background_accuracy, 'o-',
        color='#30827e', ms=3, label='Background removed')
    axes[1].set(xlabel='Epoch', ylabel='Validation identity retrieval (%)', ylim=(0, 100))
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(checkpoints.epoch, checkpoints.neighbor_error_change_vs_DUNL_percent,
        'o-', color='#7851a9', ms=3)
    axes[2].axhline(0, color='#888888', lw=.8)
    axes[2].set(xlabel='Epoch', ylabel='Neighbor error change vs DUNL (%)', title='Validation · lower is better')
    for axis in axes:
        axis.axvline(start, color='#aaaaaa', ls=':', lw=.8)
        axis.set_xticks(np.arange(0, last+1, 10))
        axis.grid(axis='y', alpha=.15)
    fig.savefig(output/'checkpoint_training.png')
    plt.close(fig)
    print('Saved Ward similarity matrices, dendrograms, unit order, and checkpoint curves.', flush=True)
