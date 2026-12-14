"""Checkpoint kNN communities, independently fitted UMAPs, and neighborhood retention."""
import hashlib
from importlib.metadata import version

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler
import umap

from src.data.io import resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.clustering.clustering import communities


def match_cluster_colors(labels, reference):
    """Match group colors by maximum total overlap; preserve unmatched groups."""
    current_ids, reference_ids = np.unique(labels), np.unique(reference)
    overlap = np.array([[np.sum((labels == a) & (reference == b))
        for b in reference_ids] for a in current_ids])
    rows, columns = linear_sum_assignment(overlap, maximize=True)
    mapping = {int(current_ids[i]): int(reference_ids[j]) for i, j in zip(rows, columns)
        if overlap[i, j] > 0}
    next_id = int(reference_ids.max())+1
    for cluster in current_ids:
        if cluster not in mapping:
            mapping[int(cluster)] = next_id
            next_id += 1
    return np.array([mapping[int(label)] for label in labels]), mapping


def align_coordinates(coordinates, reference):
    """Translate and rotate/reflect only; keep all within-map distances intact."""
    center, target_center = coordinates.mean(0), reference.mean(0)
    rotation, _ = orthogonal_procrustes(coordinates-center, reference-target_center)
    aligned = (coordinates-center) @ rotation+target_center
    translation = target_center-center @ rotation
    return aligned, rotation, translation


def neighbor_retention(first, second):
    """Fraction of directed kNN sets shared by each corresponding neuron."""
    if first.shape != second.shape:
        raise ValueError('Neighbor comparisons require the same units and k')
    return (first[:, :, None] == second[:, None, :]).any(axis=2).mean(axis=1)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    parent = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(cfg.unit_filters) != OmegaConf.to_container(parent.unit_filters):
        raise ValueError('Current unit filters differ from source embeddings')
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Source cohort fails the current shared unit filters')
    if not np.array_equal(units.unit_index, np.arange(len(units))):
        raise ValueError('Embeddings require the original contiguous unit order')
    epochs = list(cfg.epochs)
    if epochs != sorted(set(epochs)) or cfg.reference_epoch not in epochs:
        raise ValueError('Epochs must be unique, sorted, and include the reference epoch')
    if not 1 <= cfg.clustering.neighbors < len(units):
        raise ValueError('k must be between one and the number of units minus one')
    paths = {epoch: source/'embeddings'/f'epoch_{epoch:03d}.npz' for epoch in epochs}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(path)
    cfg.resolved = dict(
        units=len(units), feature_dimensions=256,
        features='Four choice/outcome condition means of the 64D pre-projection encoder embedding',
        feature_split='Same seeded training-trial profiles and population contexts at every checkpoint',
        source_fingerprint=parent.resolved.feature_fingerprint,
        clustering='Weighted union kNN graph, Euclidean distance on standardized full features; Louvain',
        umap='Independent fits with identical settings; standardized features then PCA; no UMAP coordinates used for clustering',
        alignment='Rigid least-squares rotation/reflection and translation to the reference epoch; no scaling or warping',
        cluster_colors='One-to-one maximum-overlap matching to reference communities; extra communities get additional colors',
        neighborhood_retention='Per-neuron intersection of kNN lists divided by k; equal weight per neuron',
        epoch_embedding_sha256={str(epoch): hashlib.sha256(path.read_bytes()).hexdigest()
            for epoch, path in paths.items()},
        versions={package: version(package) for package in ['numpy', 'scikit-learn', 'umap-learn', 'networkx']})
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    results, summaries = {}, []
    for epoch in epochs:
        with np.load(paths[epoch]) as saved:
            np.testing.assert_array_equal(saved['unit_index'], units.unit_index)
            learned = saved['learned']
        if learned.shape != (len(units), 4, 64) or not np.isfinite(learned).all():
            raise ValueError(f'Invalid pre-projection profiles at epoch {epoch}')
        values = StandardScaler().fit_transform(learned.reshape(len(units), -1))
        distance = pairwise_distances(values, metric='euclidean')
        np.fill_diagonal(distance, 0)
        labels, modularity = communities(distance, cfg.clustering.neighbors, cfg.seed,
            cfg.clustering.resolution)
        silhouette = silhouette_score(distance, labels, metric='precomputed')
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1, kind='stable')[:, :cfg.clustering.neighbors]
        pca = PCA(n_components=cfg.umap.pca_dimensions, random_state=cfg.seed)
        reduced = pca.fit_transform(values)
        coordinates = umap.UMAP(n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist,
            metric='euclidean', random_state=cfg.seed, n_jobs=1).fit_transform(reduced)
        results[epoch] = dict(labels=labels, neighbors=nearest, coordinates=coordinates)
        summaries.append(dict(epoch=epoch, clusters=len(np.unique(labels)),
            smallest_cluster=int(np.bincount(labels).min()), largest_cluster=int(np.bincount(labels).max()),
            modularity=modularity, silhouette=silhouette,
            pca_variance_fraction=float(pca.explained_variance_ratio_.sum())))
        print(f'Epoch {epoch}: {len(np.unique(labels))} communities; silhouette {silhouette:.3f}', flush=True)

    reference = results[cfg.reference_epoch]
    coordinate_tables, mappings, transform_rows, neighbor_tables = [], [], [], []
    for epoch, summary in zip(epochs, summaries):
        result = results[epoch]
        matched, mapping = match_cluster_colors(result['labels'], reference['labels'])
        aligned, rotation, translation = align_coordinates(result['coordinates'], reference['coordinates'])
        result.update(matched=matched, aligned=aligned)
        table = units[['unit_index', 'global_unit_id', 'animal', 'recording_file',
            'brain_region', 'label', 'decoder_label']].copy()
        table.insert(0, 'epoch', epoch)
        table['cluster'] = result['labels']+1
        table['matched_cluster'] = matched+1
        table['reference_cluster'] = reference['labels']+1
        table[['umap_raw_x', 'umap_raw_y']] = result['coordinates']
        table[['umap_x', 'umap_y']] = aligned
        table['neighbor_retention_to_reference'] = neighbor_retention(result['neighbors'], reference['neighbors'])
        coordinate_tables.append(table)
        summary.update(neighbor_retention_to_reference=float(table.neighbor_retention_to_reference.mean()),
            adjusted_rand_to_reference=float(adjusted_rand_score(result['labels'], reference['labels'])),
            matched_assignment_fraction=float((matched == reference['labels']).mean()))
        for cluster, color in mapping.items():
            take = result['labels'] == cluster
            mappings.append(dict(epoch=epoch, cluster=cluster+1, matched_cluster=color+1,
                units=int(take.sum()), reference_overlap=int(np.sum(take & (reference['labels'] == color)))))
        transform_rows.append(dict(epoch=epoch, r00=rotation[0, 0], r01=rotation[0, 1],
            r10=rotation[1, 0], r11=rotation[1, 1], tx=translation[0], ty=translation[1]))
        neighbor_tables.append(pd.DataFrame(dict(epoch=epoch,
            unit_index=np.repeat(units.unit_index, cfg.clustering.neighbors),
            rank=np.tile(np.arange(1, cfg.clustering.neighbors+1), len(units)),
            neighbor_unit_index=result['neighbors'].ravel())))
    comparison = []
    for first in epochs:
        for second in epochs:
            comparison.append(dict(first_epoch=first, second_epoch=second,
                neighbor_retention=float(neighbor_retention(results[first]['neighbors'], results[second]['neighbors']).mean()),
                adjusted_rand=float(adjusted_rand_score(results[first]['labels'], results[second]['labels']))))
    coordinates = pd.concat(coordinate_tables, ignore_index=True)
    summary = pd.DataFrame(summaries)
    comparison = pd.DataFrame(comparison)
    coordinates.to_csv(output/'epoch_coordinates.csv', index=False)
    summary.to_csv(output/'epoch_summary.csv', index=False)
    comparison.to_csv(output/'epoch_agreement.csv', index=False)
    pd.DataFrame(mappings).to_csv(output/'cluster_color_matching.csv', index=False)
    pd.DataFrame(transform_rows).to_csv(output/'umap_alignment.csv', index=False)
    pd.concat(neighbor_tables, ignore_index=True).to_csv(output/'knn_neighbors.csv', index=False)
    from src.experiments.responses.dunl_contrastive_epoch_maps_plot import plot_results
    plot_results(coordinates, summary, comparison, cfg)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved epoch comparisons: {output}', flush=True)
