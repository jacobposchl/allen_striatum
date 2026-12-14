"""Ward clustering in the original outcome-difference space; descriptive anatomy overlays."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, dendrogram, is_valid_linkage, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.data.io import require_compute


REGION_COLORS = {'CP': '#c99712', 'ACB': '#344e66'}


def plot_matrices(frame, tree, order, similarity, distances, colors, output, dpi):
    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(6, 2, height_ratios=[1.2, .16, .16, 6, .6, .22],
                           left=.11, right=.97, bottom=.14, top=.90, wspace=.23, hspace=.12)
    ticks = np.unique(np.r_[np.arange(0, len(frame), 8), len(frame)-1])
    ordered = frame.iloc[order]
    strips = [('Ward cluster', [colors[c] for c in ordered.cluster]),
              ('Region', [REGION_COLORS[r] for r in ordered.region])]
    for column, (values, title, cmap, low, high) in enumerate([
            (similarity, 'Cosine similarity (direction)', 'RdBu_r', -1, 1),
            (distances, 'Euclidean distance (Ward input)', 'magma_r', 0, distances.max())]):
        ax = fig.add_subplot(grid[0, column])
        plotted = dendrogram(tree, ax=ax, no_labels=True, color_threshold=0, above_threshold_color='#444444')
        np.testing.assert_array_equal(plotted['leaves'], order)
        ax.set_title(title, pad=10)
        ax.set_ylabel('Ward height', fontsize=9)
        ax.set_xticks([])
        ax.spines[['top', 'right', 'bottom']].set_visible(False)
        for row, (label, values_strip) in enumerate(strips, start=1):
            ax = fig.add_subplot(grid[row, column])
            ax.imshow(np.array([to_rgba(c) for c in values_strip])[None], aspect='auto', interpolation='nearest')
            ax.set(xticks=[], yticks=[])
            if column == 0:
                ax.set_ylabel(label, rotation=0, ha='right', va='center', labelpad=10, fontsize=9)
        ax = fig.add_subplot(grid[3, column])
        im = ax.imshow(values[np.ix_(order, order)], cmap=cmap, vmin=low, vmax=high, interpolation='nearest', aspect='auto')
        ax.set(xticks=ticks, yticks=ticks, xticklabels=ordered.unit_id.iloc[ticks], yticklabels=ordered.unit_id.iloc[ticks],
               xlabel='Neuron ID · Ward leaf order', ylabel='Neuron ID · same Ward leaf order')
        ax.tick_params(labelsize=8)
        fig.colorbar(im, cax=fig.add_subplot(grid[5, column]), orientation='horizontal')
    handles = [Patch(color=color, label=f'Cluster {cluster}') for cluster, color in colors.items()]
    handles += [Patch(color=color, label=region) for region, color in REGION_COLORS.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, bbox_to_anchor=(.5, .025))
    fig.suptitle(f'Reward − omission vectors · {len(frame)} neurons\nWard fit to original 256D vectors; both matrices share its leaf order', fontsize=15)
    fig.savefig(output / 'ward_similarity_matrix.png', dpi=dpi)
    plt.close(fig)


def plot_umap(frame, composition, colors, output, dpi):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained', gridspec_kw={'width_ratios': [1.3, 1.3, 1]})
    for ax, column, palette, title in [(axes[0], 'cluster', colors, 'Same UMAP · colored by Ward cluster'),
                                      (axes[1], 'region', REGION_COLORS, 'Same UMAP · colored by anatomy')]:
        for label, color in palette.items():
            subset = frame.loc[frame[column] == label]
            text = f'Cluster {label}' if column == 'cluster' else label
            ax.scatter(subset.umap_1, subset.umap_2, c=color, s=48, edgecolors='white', linewidths=.4,
                       label=f'{text} (n={len(subset)})')
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.legend(fontsize=9)
        ax.set_aspect('equal', adjustable='datalim')
        ax.spines[['top', 'right']].set_visible(False)
    bottom = np.zeros(len(composition))
    for region, color in REGION_COLORS.items():
        counts = composition[region].to_numpy()
        axes[2].bar(composition.index, counts, bottom=bottom, color=color, label=region, width=.65)
        for cluster, count, base in zip(composition.index, counts, bottom):
            if count:
                axes[2].text(cluster, base+count/2, f'{count} {region}', ha='center', va='center', color='white', fontsize=11)
        bottom += counts
    axes[2].set(title='Anatomy within each cluster', ylabel='Number of neurons',
                xticks=composition.index, xticklabels=[f'Cluster {i}' for i in composition.index], ylim=(0, bottom.max()*1.12))
    axes[2].spines[['top', 'right']].set_visible(False)
    fig.suptitle('Clusters fit in original latent space · existing UMAP coordinates reused unchanged', fontsize=14)
    fig.savefig(output / 'umap_ward_clusters.png', dpi=dpi)
    plt.close(fig)


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    vectors = pd.read_csv(source / 'difference_vectors.csv')
    coordinates = pd.read_csv(source / 'coordinates.csv')
    if vectors.unit_id.duplicated().any() or coordinates.unit_id.duplicated().any():
        raise ValueError('Neuron IDs must be unique')
    if set(vectors.unit_id) != set(coordinates.unit_id):
        raise ValueError('Vectors and UMAP metadata have different neuron identities')
    frame = coordinates.set_index('unit_id').loc[vectors.unit_id].reset_index()
    values = vectors.filter(regex=r'^latent_').to_numpy(float)
    if values.shape[1] != 256 or not np.isfinite(values).all() or not np.isfinite(frame[['umap_1', 'umap_2']]).all().all():
        raise ValueError('Require finite 256D vectors and matching UMAP coordinates')
    if not 2 <= cfg.clusters < min(len(frame), 11):
        raise ValueError('Choose 2–10 clusters, fewer than the number of neurons')
    norms = np.linalg.norm(values, axis=1)
    if (norms == 0).any():
        raise ValueError('Cosine similarity is undefined for zero vectors')
    distances = squareform(pdist(values, metric='euclidean'))
    similarity = 1 - squareform(pdist(values, metric='cosine'))
    np.testing.assert_allclose(similarity, (values / norms[:, None]) @ (values / norms[:, None]).T, atol=1e-12)
    tree = linkage(values, method='ward', metric='euclidean', optimal_ordering=True)
    is_valid_linkage(tree, throw=True)
    order = leaves_list(tree)
    frame['cluster'] = cut_tree(tree, n_clusters=cfg.clusters).ravel() + 1
    if frame.cluster.nunique() != cfg.clusters:
        raise ValueError('Ward cut did not produce the requested cluster count')
    frame['vector_norm'] = norms
    frame['ward_leaf_position'] = np.argsort(order)
    composition = pd.crosstab(frame.cluster, frame.region).reindex(columns=['CP', 'ACB'], fill_value=0)
    summary = frame.groupby('cluster').vector_norm.agg(['count', 'mean', 'median']).rename(
        columns={'count': 'neurons', 'mean': 'mean_vector_norm', 'median': 'median_vector_norm'}).join(composition)
    metrics = pd.Series(dict(neurons=len(frame), dimensions=values.shape[1], clusters=cfg.clusters,
        adjusted_rand_index_vs_region=adjusted_rand_score(frame.region, frame.cluster),
        euclidean_silhouette=silhouette_score(values, frame.cluster),
        median_pairwise_cosine=np.median(similarity[np.triu_indices(len(frame), 1)])), name='value')
    colors = {cluster: matplotlib.colors.to_hex(plt.get_cmap('tab10')(cluster-1)) for cluster in composition.index}
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    frame.to_csv(output / 'cluster_assignments.csv', index=False)
    summary.to_csv(output / 'cluster_summary.csv')
    metrics.rename_axis('metric').to_csv(output / 'clustering_metrics.csv')
    pd.DataFrame(similarity[np.ix_(order, order)], index=frame.unit_id.iloc[order],
                 columns=frame.unit_id.iloc[order]).rename_axis('unit_id').to_csv(output / 'cosine_similarity.csv')
    pd.DataFrame(tree, columns=['left_node', 'right_node', 'ward_height', 'neurons']).to_csv(output / 'ward_linkage.csv', index=False)
    plot_matrices(frame, tree, order, similarity, distances, colors, output, cfg.plot_dpi)
    plot_umap(frame, composition, colors, output, cfg.plot_dpi)
    methods = (f'{len(frame)} neurons × {values.shape[1]} dimensions. Vectors are reward mean minus omission mean from the filtered reconstruction model. '
        f'Ward agglomeration uses raw Euclidean geometry; the hierarchy is cut to {cfg.clusters} clusters. '
        'No unit-length normalization, feature standardization, PCA, UMAP, or anatomy labels enter clustering. '
        'Cosine similarity shows direction agreement and is displayed in Ward leaf order; it is not the distance used by Ward. '
        'Euclidean distance incorporates magnitude as well as direction. Cluster numbers are arbitrary. '
        'The existing UMAP is joined by neuron ID and reused unchanged. '
        'Anatomy labels are added only after clustering. Adjusted Rand index compares the partitions (1 = identical; near 0 = chance-level agreement). '
        'Silhouette describes separation for this chosen partition and does not establish a natural cluster count. '
        'The chosen two-cluster hypothesis is exploratory; this analysis does not test cluster stability or independent-recording replication.')
    html = '<!doctype html><meta charset="utf-8"><title>Ward clusters of outcome differences</title>'
    html += '<style>body{font:16px system-ui;max-width:1600px;margin:30px auto;padding:0 24px;line-height:1.6}img{width:100%}td,th{padding:8px;text-align:right}</style>'
    html += f'<h1>Ward clustering of reward − omission vectors</h1><p>{cfg.clusters} clusters fitted without anatomy labels. '
    html += f'Adjusted Rand agreement with CP/ACB: {metrics["adjusted_rand_index_vs_region"]:.3f}. '
    html += 'The cluster counts below show how the partitions overlap.</p>' + summary.round(3).to_html()
    for name, title in [('ward_similarity_matrix', 'Ward-ordered similarity and distance matrices'),
                        ('umap_ward_clusters', 'Existing UMAP colored by cluster and anatomy')]:
        html += f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>'
    html += '<details><summary>Methods and interpretation</summary><p>' + methods + '</p>' + metrics.round(4).to_frame().to_html() + '</details>'
    (output / 'index.html').write_text(html)
    print(summary.round(4).to_string(), flush=True)
    print(metrics.round(4).to_string(), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
