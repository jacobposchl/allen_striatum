"""Cosine similarity and average-linkage hierarchy in full response space."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from scipy.spatial.distance import squareform
from threadpoolctl import threadpool_limits
from umap import UMAP

from src.data.io import resolve
from src.experiments.tuning.bout_response_maps import load_responses


def run(cfg):
    points, _, normalized = load_responses(cfg)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(output / 'normalized_coordinates.csv')
    pd.testing.assert_frame_equal(points[['unit_id', 'condition']], previous[['unit_id', 'condition']])
    np.testing.assert_allclose(points.magnitude_hz, previous.magnitude_hz)
    if cfg.get('split_conditions', False):
        for condition in ['left_reward', 'right_reward', 'left_omission', 'right_omission']:
            selected = points.condition.eq(condition).to_numpy()
            subset = points.loc[selected].reset_index(drop=True)
            assert subset.unit_id.is_unique
            plot_group(cfg, subset, normalized[selected], output / 'by_condition' / condition,
                       condition.replace('_', ' · ').title())
    else:
        plot_group(cfg, points, normalized, output)


def plot_group(cfg, points, normalized, output, condition_title=None,
               response_label='Normalized responses'):
    """Fit an independent hierarchy for the supplied full-dimensional curves."""
    output.mkdir(parents=True, exist_ok=True)
    similarity = np.clip(normalized @ normalized.T, -1, 1)
    similarity = (similarity + similarity.T) / 2
    np.fill_diagonal(similarity, 1)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        hierarchy = linkage(squareform(1 - similarity, checks=True),
                            method='average', optimal_ordering=True)
    order = leaves_list(hierarchy)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(points)))
    ordered = points.iloc[order].copy()
    ordered.insert(0, 'leaf_rank', np.arange(1, len(points) + 1))
    ordered.to_csv(output / 'normalized_hierarchical_row_order.csv', index=False)
    pd.DataFrame(hierarchy, columns=['left_node', 'right_node', 'distance', 'response_count']).to_csv(
        output / 'normalized_hierarchical_linkage.csv', index=False)

    fig = plt.figure(figsize=(11, 10))
    title = ('December 10 · ' + condition_title) if condition_title else 'December 10 · Normalized response similarity'
    fig.suptitle(title, fontsize=22, y=.98)
    count_label = 'neurons' if condition_title else 'neuron × trial-category responses'
    fig.text(.5, .925, f'{len(points)} {count_label} · {response_label} · '
             'Average-linkage hierarchical clustering', ha='center', fontsize=12)
    tree_ax = fig.add_axes([.19, .77, .65, .13])
    tree = dendrogram(hierarchy, ax=tree_ax, no_labels=True,
                      color_threshold=0, above_threshold_color='#555555')
    np.testing.assert_array_equal(tree['leaves'], order)
    tree_ax.set_title('Cosine distance', fontsize=10, loc='left', pad=6)
    tree_ax.spines[['top', 'right', 'bottom']].set_visible(False)
    tree_ax.tick_params(axis='x', bottom=False)

    ax = fig.add_axes([.19, .155, .65, .60])
    image = ax.imshow(similarity[np.ix_(order, order)], cmap='RdBu_r',
                      vmin=-1, vmax=1, interpolation='nearest', aspect='auto',
                      extent=[.5, len(points)+.5, len(points)+.5, .5])
    ticks = ([1] + [t for t in range(25, len(points), 25) if len(points)-t > 10] + [len(points)]
             if condition_title else [1, 100, 200, 300, len(points)])
    ax.set(xticks=ticks, yticks=ticks,
           xlabel='Neurons (hierarchical order)' if condition_title else 'Neuron × trial-category response (hierarchical order)',
           ylabel='Neurons' if condition_title else 'Neuron × trial-category response')
    ax.yaxis.set_label_coords(-.24, .5)
    cax = fig.add_axes([.87, .28, .022, .35])
    fig.colorbar(image, cax=cax, ticks=[-1, -.5, 0, .5, 1], label='Cosine similarity')

    annotations = [
        ('condition', 'Trial type', {'left_reward': ('LR', '#db4c97'),
                                    'right_reward': ('RR', '#8054bd'),
                                    'left_omission': ('LO', '#ed8d22'),
                                    'right_omission': ('RO', '#139d7c')}),
        ('region', 'Region', {'CP': ('CP', '#c99419'), 'ACB': ('ACB', '#334b62')}),
        ('cell_type', 'Cell type', {'D1': ('D1', '#7b3294'), 'D2': ('D2', '#008837'),
                                  'Unlabeled': ('Unlabeled', '#bdbdbd')})]
    handles = []
    if condition_title:
        annotations = annotations[1:]
    for i, (column, title, palette) in enumerate(annotations):
        strip = fig.add_axes([.085 + .024*i, .155, .014, .60])
        colors = np.array([to_rgba(palette[value][1]) for value in ordered[column]])
        strip.imshow(colors[:, None, :], aspect='auto', interpolation='nearest')
        strip.set_title(title, rotation=90, fontsize=9, pad=8)
        strip.set_axis_off()
        handles.extend(Patch(facecolor=color, label=label) for label, color in palette.values())
    legend = fig.legend(handles=handles, ncol=len(handles), loc='lower center', bbox_to_anchor=(.51, .035),
                        frameon=False, fontsize=10, columnspacing=1.2)
    if condition_title:
        # Preserve the matrix's physical size while adding a column of two maps.
        fig.set_size_inches(17, 10)
        for existing_ax in fig.axes:
            x, y, width, height = existing_ax.get_position().bounds
            existing_ax.set_position([x * 11 / 17, y, width * 11 / 17, height])
        legend.set_bbox_to_anchor((.51 * 11 / 17, .035))
        with threadpool_limits(limits=int(cfg.cpu_threads)):
            coordinates = UMAP(
                n_components=2, n_neighbors=min(int(cfg.n_neighbors), len(points) - 1),
                min_dist=float(cfg.min_dist), metric='euclidean',
                random_state=int(cfg.seed), n_jobs=1,
            ).fit_transform(normalized)
        assert coordinates.shape == (len(points), 2)
        assert np.isfinite(coordinates).all()
        table = points.assign(umap_1=coordinates[:, 0], umap_2=coordinates[:, 1])
        table.to_csv(output / 'normalized_umap_coordinates.csv', index=False)
        for column, title, bottom in [('cell_type', 'Cell type', .56),
                                      ('region', 'Anatomical region', .15)]:
            map_ax = fig.add_axes([.70, bottom, .27, .32])
            palette = next(palette for key, _, palette in annotations if key == column)
            # Draw untagged units first so they do not obscure tagged units.
            values = sorted(palette, key=lambda value: value != 'Unlabeled')
            for value in values:
                label, color = palette[value]
                selected = points[column].eq(value).to_numpy()
                map_ax.scatter(*coordinates[selected].T, s=36, color=color,
                               label='Untagged' if value == 'Unlabeled' else label,
                               alpha=.85, edgecolors='none')
            map_ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
            map_ax.spines[['top', 'right']].set_visible(False)
            map_ax.legend(loc='best', fontsize=10, framealpha=.9)
    path = output / 'normalized_response_similarity_hierarchical.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Saved {path}', flush=True)
    print(f'Similarity range: {similarity.min():.3f} to {similarity.max():.3f}')
