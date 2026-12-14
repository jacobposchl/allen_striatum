"""Response motifs at multiple resolutions, with block-held-out shape evaluation."""
import time
from itertools import combinations

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, triu
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def centers_for(features, labels):
    return np.stack([features[labels == label].mean(axis=0, dtype=np.float64)
                     for label in np.unique(labels)])


def cut_tree(tree, count, leaf_order=None):
    labels = fcluster(tree, t=count, criterion='maxclust')
    if leaf_order is None:
        leaf_order = np.arange(len(labels))
    order = pd.unique(labels[leaf_order])
    mapping = {old: new for new, old in enumerate(order)}
    result = np.array([mapping[label] for label in labels])
    if len(order) != count:
        raise ValueError(f'Ward produced {len(order)} groups instead of {count}')
    return result


def balanced_positions(table, count, rng):
    rows = []
    for _, group in table.groupby('unit_index', sort=True):
        if len(group) < count:
            raise ValueError('Insufficient eligible trials for balanced sampling')
        ordered = group.sort_values(['goCue_start_time', 'source_trial_row']).index.to_numpy()
        rows.extend(int(rng.choice(block)) for block in np.array_split(ordered, count))
    return np.asarray(rows)


def nearest_template(features, centers):
    distance = (np.square(features).sum(axis=1, keepdims=True)
                + np.square(centers).sum(axis=1)[None, :] - 2 * features @ centers.T)
    labels = distance.argmin(axis=1)
    return labels, np.maximum(distance[np.arange(len(features)), labels], 0)


def load_data(cfg):
    source, cache = resolve(cfg.source), resolve(cfg.cache)
    saved = OmegaConf.load(source/'config.yaml')
    filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(filters):
        raise ValueError('Saved unit filters do not match current defaults')
    units = pd.read_csv(cache/'units.csv')
    if not unit_filter_mask(units, filters).all():
        raise ValueError('A cached unit fails the shared eligibility filters')
    original = pd.read_csv(source/'trial_shapes.csv')
    original['cache_row'] = np.arange(len(original))
    table = original[original['shape'] > 0].copy().reset_index(drop=True)
    with np.load(cache/'reconstructions.npz') as data:
        if str(data['fingerprint']) != saved.resolved.source_fingerprint:
            raise ValueError('Reconstruction cache fingerprint mismatch')
        rates = data['rates']
        if len(rates) != len(original):
            raise ValueError('Trial and reconstruction rows do not match')
        features = rates[table.cache_row.to_numpy()].astype(np.float32)
        times = data['times']
    features -= features.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norm < 1e-7):
        raise ValueError('Invalid normalized trial shapes')
    features /= norm[:, None]
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)
    table = table.merge(units[['unit_index', 'global_unit_id', 'animal',
                              'recording_file', 'label', 'ccf_acronym']],
                        on='unit_index', how='left', validate='many_to_one')
    if table.animal.isna().any():
        raise ValueError('Missing trial metadata')
    table['feature_row'] = np.arange(len(table))
    lookup = pd.Series(table.index.to_numpy(), index=table.cache_row)
    ward = resolve(cfg.ward_source)
    sample = pd.read_csv(ward/'ordered_trials.csv').sort_values('sample_index')
    rows = lookup.loc[sample.cache_row].to_numpy()
    np.testing.assert_array_equal(table.iloc[rows].unit_index, sample.unit_index)
    tree = pd.read_csv(ward/'ward_linkage.csv').to_numpy()
    if len(tree) != len(sample) - 1:
        raise ValueError('Saved Ward tree does not match its sample')
    ward_config = OmegaConf.load(ward/'config.yaml')
    if ward_config.resolved.source_fingerprint != saved.resolved.source_fingerprint:
        raise ValueError('Saved Ward tree uses different curves')
    return table, features, times, rows, tree, np.argsort(sample.ward_order.to_numpy()), filters, saved


def evaluate_blocks(table, features, cfg, output):
    train = table[table.split == 'train']
    evaluation = {split: table.index[table.split == split].to_numpy()
                  for split in ['validation', 'test']}
    rng = np.random.default_rng(cfg.seed + 900)
    audit = balanced_positions(table.loc[evaluation['test']], cfg.audit_trials_per_unit, rng)
    scores, unit_scores, selected, assignments, all_centers = [], [], [], {}, {}
    for repeat in range(cfg.evaluation_repeats):
        rng = np.random.default_rng(cfg.seed + 1000 + repeat)
        rows = balanced_positions(train, cfg.fit_trials_per_unit, rng)
        if any(np.intersect1d(rows, values).size for values in evaluation.values()):
            raise ValueError('Fit and evaluation trials overlap')
        selected.append(pd.DataFrame({'repeat': repeat, 'cache_row': table.iloc[rows].cache_row}))
        x = features[rows].astype(np.float64)
        tree = linkage(x, method='ward', metric='euclidean')
        baseline_center = x.mean(axis=0, keepdims=True)
        for count in cfg.group_counts:
            labels = cut_tree(tree, count)
            centers = centers_for(x, labels)
            all_centers[repeat, count] = centers
            assignments[repeat, count] = nearest_template(features[audit], centers)[0]
            for split, test_rows in evaluation.items():
                _, error = nearest_template(features[test_rows], centers)
                _, baseline = nearest_template(features[test_rows], baseline_center)
                frame = table.iloc[test_rows][['unit_index', 'animal']].copy()
                frame['error'], frame['baseline_error'] = error, baseline
                per_unit = frame.groupby(['unit_index', 'animal'], as_index=False)[['error', 'baseline_error']].mean()
                per_unit['repeat'], per_unit['groups'], per_unit['split'] = repeat, count, split
                unit_scores.append(per_unit)
                scores.append(dict(repeat=repeat, groups=count, split=split,
                                   mean_error=float(per_unit.error.mean()),
                                   baseline_error=float(per_unit.baseline_error.mean()),
                                   explained_shape_variance=1-float(per_unit.error.mean()/per_unit.baseline_error.mean())))
        pd.DataFrame(scores).to_csv(output/'heldout_scores.csv', index=False)
        print(f'Ward evaluation {repeat + 1}/{cfg.evaluation_repeats} complete.', flush=True)
    stability = []
    for count in cfg.group_counts:
        for a, b in combinations(range(cfg.evaluation_repeats), 2):
            ca, cb = all_centers[a, count], all_centers[b, count]
            correlation = ca @ cb.T / (np.linalg.norm(ca, axis=1)[:, None] * np.linalg.norm(cb, axis=1)[None, :])
            left, right = linear_sum_assignment(-correlation)
            stability.append(dict(groups=count, repeat_a=a, repeat_b=b,
                heldout_assignment_ari=adjusted_rand_score(assignments[a, count], assignments[b, count]),
                matched_mean_curve_correlation=float(correlation[left, right].mean()),
                matched_min_curve_correlation=float(correlation[left, right].min())))
    scores, stability = pd.DataFrame(scores), pd.DataFrame(stability)
    pd.concat(unit_scores, ignore_index=True).to_csv(output/'heldout_unit_scores.csv', index=False)
    pd.concat(selected, ignore_index=True).to_csv(output/'fit_trial_samples.csv', index=False)
    stability.to_csv(output/'ward_resampling_stability.csv', index=False)
    table.loc[audit, ['cache_row', 'unit_index', 'split']].to_csv(output/'stability_audit_trials.csv', index=False)
    summary = scores.groupby(['groups', 'split']).agg(
        error=('mean_error', 'mean'), explained=('explained_shape_variance', 'mean'),
        explained_low=('explained_shape_variance', lambda x: x.quantile(.05)),
        explained_high=('explained_shape_variance', lambda x: x.quantile(.95))).reset_index()
    summary.to_csv(output/'heldout_summary.csv', index=False)
    return scores, stability


def leiden_comparison(x, tree, leaf_order, table, sample_rows, cfg, output):
    import igraph as ig
    import leidenalg as la

    print('Building exact nearest-neighbor graphs on the balanced sample.', flush=True)
    neighbors = NearestNeighbors(n_neighbors=max(cfg.leiden.neighbors), algorithm='brute', metric='euclidean').fit(x)
    distance, indices = neighbors.kneighbors()
    if np.any(indices == np.arange(len(x))[:, None]):
        raise ValueError('Neighbor graph contains self-neighbors')
    rng = np.random.default_rng(cfg.seed + 700)
    audit = rng.choice(len(x), min(cfg.silhouette_sample, len(x)), replace=False)
    audit_distance = cdist(x[audit], x[audit])
    pd.DataFrame([dict(groups=count, silhouette=float(silhouette_score(
        audit_distance, cut_tree(tree, count, leaf_order)[audit], metric='precomputed')))
        for count in cfg.group_counts]).to_csv(output/'ward_separation_scores.csv', index=False)
    results, label_records, partitions = [], [], {}
    primary = None
    for k in cfg.leiden.neighbors:
        sigma = np.maximum(distance[:, k-1], 1e-8)
        weights = np.exp(-np.square(distance[:, :k]) / (sigma[:, None] * sigma[indices[:, :k]]))
        directed = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(x)), k), indices[:, :k].ravel())), shape=(len(x), len(x)))
        symmetric = directed.maximum(directed.T)
        edges = triu(symmetric, k=1).tocoo()
        graph = ig.Graph(n=len(x), edges=list(zip(edges.row.tolist(), edges.col.tolist())), directed=False)
        graph.es['weight'] = edges.data.tolist()
        resolutions = cfg.leiden.resolutions if k == cfg.leiden.primary_neighbors else [cfg.leiden.primary_resolution]
        for resolution in resolutions:
            for seed in cfg.leiden.seeds:
                partition = la.find_partition(graph, la.RBConfigurationVertexPartition,
                    weights='weight', resolution_parameter=resolution, seed=seed, n_iterations=-1)
                raw = np.asarray(partition.membership)
                order = pd.unique(raw[leaf_order])
                mapping = {old: new for new, old in enumerate(order)}
                labels = np.array([mapping[label] for label in raw])
                count = len(order)
                matched_ward = cut_tree(tree, count, leaf_order)
                if len(np.unique(labels[audit])) < 2:
                    silhouette = np.nan
                else:
                    silhouette = silhouette_score(audit_distance, labels[audit], metric='precomputed')
                results.append(dict(neighbors=k, resolution=resolution, seed=seed, groups=count,
                    min_group=int(np.bincount(labels).min()), max_group=int(np.bincount(labels).max()),
                    silhouette=float(silhouette), ward_matched_count_ari=adjusted_rand_score(matched_ward, labels),
                    graph_components=len(graph.connected_components())))
                partitions[k, float(resolution), seed] = labels
                column = f'neighbors{k}_resolution{resolution:g}_seed{seed}'
                label_records.append(pd.Series(labels + 1, name=column))
                if k == cfg.leiden.primary_neighbors and resolution == cfg.leiden.primary_resolution and seed == cfg.leiden.seeds[0]:
                    primary = labels
                print(f'Leiden k={k}, resolution={resolution:g}, seed={seed}: {count} groups.', flush=True)
        pd.DataFrame(results).to_csv(output/'leiden_resolution_scores.csv', index=False)
    if primary is None:
        raise ValueError('Primary Leiden setting was not evaluated')
    stability = []
    for (k, resolution, seed_a), labels in partitions.items():
        for seed_b in cfg.leiden.seeds:
            if seed_b <= seed_a or (k, resolution, seed_b) not in partitions:
                continue
            stability.append(dict(neighbors=k, resolution=resolution, seed_a=seed_a, seed_b=seed_b,
                ari=adjusted_rand_score(labels, partitions[k, resolution, seed_b])))
    pd.DataFrame(stability).to_csv(output/'leiden_seed_stability.csv', index=False)
    pd.concat([table.iloc[sample_rows][['cache_row']].reset_index(drop=True), *label_records], axis=1).to_csv(
        output/'leiden_sample_assignments.csv', index=False)
    return primary, pd.DataFrame(results), dict(igraph=ig.__version__, leidenalg=la.__version__)


def run(cfg):
    require_compute()
    started = time.monotonic()
    output = resolve(cfg.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    table, features, times, rows, tree, leaf_order, filters, saved = load_data(cfg)
    output.mkdir(parents=True)
    cfg.unit_filters = filters
    cfg.resolved = dict(source_fingerprint=saved.resolved.source_fingerprint,
        eligible_trials=len(table), units=int(table.unit_index.nunique()), descriptive_sample=len(rows),
        normalization='Temporal mean subtraction then unit L2 norm per 110-bin DUNL trial curve',
        evaluation=f'Fit {cfg.fit_trials_per_unit} trials per neuron from original chronological training split; evaluate all validation and test curves separately; purged split excluded',
        repeats=f'{cfg.evaluation_repeats} independent balanced training subsamples; percentile ranges describe sampling sensitivity, not biological confidence intervals',
        score='Equal-neuron mean squared L2 error to nearest training-group mean; explained fraction relative to one training grand-mean curve',
        scope='Held-out approximation of frozen DUNL response shapes, not forecasting spikes or predicting trial identity',
        descriptive_tree='Existing all-period balanced Ward sample, distinct from train-only evaluation fits',
        display_groups='Eight is a prespecified illustrative resolution, not an estimated true number of classes',
        graph='Exact Euclidean kNN; union-symmetrized locally scaled Gaussian edge weights; Leiden RBConfiguration objective',
        umap='Existing full-data layout as gray background; only the genuinely clustered 13,696 trials receive cluster colors')
    OmegaConf.save(cfg, output/'config.yaml')
    x = features[rows].astype(np.float64)
    labels = {count: cut_tree(tree, count, leaf_order) for count in cfg.group_counts}
    assignments = table.iloc[rows].copy()
    for count, lab in labels.items():
        assignments[f'ward_k{count:02d}'] = lab + 1
    assignments.to_csv(output/'ward_sample_assignments.csv', index=False)
    centers = {count: centers_for(x, lab) for count, lab in labels.items()}
    pd.DataFrame([dict(groups=count, group=group + 1, time_s=float(t), mean_shape=float(value))
                  for count, means in centers.items() for group, mean in enumerate(means)
                  for t, value in zip(times, mean * np.sqrt(len(times)))]).to_csv(output/'ward_mean_curves.csv', index=False)
    from src.experiments.responses.dunl_shape_clustering_plot import draw_profiles, draw_resolution_overview, draw_validation, draw_umap, draw_leiden
    for count, lab in labels.items():
        draw_profiles(x, lab, times, cfg, output/f'ward_motifs_k{count:02d}.png')
    draw_resolution_overview(centers, times, cfg, output)
    print('Saved Ward motif profiles at all six resolutions.', flush=True)
    scores, stability = evaluate_blocks(table, features, cfg, output)
    draw_validation(scores, stability, cfg, output)
    leiden, leiden_scores, versions = leiden_comparison(x, tree, leaf_order, table, rows, cfg, output)
    draw_profiles(x, leiden, times, cfg, output/'leiden_motifs.png')
    matched_ward = cut_tree(tree, len(np.unique(leiden)), leaf_order)
    draw_leiden(matched_ward, leiden, leiden_scores, cfg, output)
    umap = pd.read_csv(resolve(cfg.umap_source)/'trial_coordinates.csv')
    np.testing.assert_array_equal(umap.cache_row, table.cache_row)
    coordinates = umap[['umap_1', 'umap_2']].to_numpy()
    draw_umap(coordinates, rows, labels, leiden, cfg, output)
    stats = []
    for method, count, lab in [('Ward', k, v) for k, v in labels.items()] + [('Leiden', len(np.unique(leiden)), leiden)]:
        for group in np.unique(lab):
            members = table.iloc[rows[lab == group]]
            mean = x[lab == group].mean(axis=0)
            stats.append(dict(method=method, groups=count, group=int(group + 1), trials=len(members),
                neurons=int(members.unit_index.nunique()), animals=int(members.animal.nunique()),
                median_spike_count=float(members.spike_count.median()),
                peak_s=float(times[mean.argmax()]), trough_s=float(times[mean.argmin()]),
                mean_curve_norm=float(np.linalg.norm(mean))))
    pd.DataFrame(stats).to_csv(output/'motif_summary.csv', index=False)
    cfg.resolved.leiden_primary_groups = int(len(np.unique(leiden)))
    cfg.resolved.leiden_vs_ward_display_ari = float(adjusted_rand_score(labels[cfg.display_groups], leiden))
    cfg.resolved.leiden_vs_ward_matched_count_ari = float(adjusted_rand_score(matched_ward, leiden))
    cfg.resolved.versions = versions
    cfg.resolved.elapsed_seconds = round(time.monotonic() - started, 2)
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Clustering comparison complete: {output}', flush=True)
