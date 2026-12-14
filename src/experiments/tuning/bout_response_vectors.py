"""Cosine response geometry with original-space clustering and trial-split checks."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import linkage, cut_tree, leaves_list
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits
from umap import UMAP

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.bout_response_vector_plots import plot_analysis, plot_validation, plot_cut_comparison

CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def trial_vectors(spikes, onsets, trial_ids, edges, baseline_bounds):
    """Subtract matched bout baselines, then average bouts within each trial."""
    counts = np.diff(np.searchsorted(spikes, onsets[:, None] + edges, side='left'), axis=1)
    baseline = np.diff(np.searchsorted(
        spikes, onsets[:, None] + baseline_bounds, side='left'), axis=1)
    changes = counts / np.diff(edges) - baseline / np.diff(baseline_bounds)
    ids, inverse = np.unique(trial_ids, return_inverse=True)
    values = np.zeros((len(ids), len(edges) - 1))
    np.add.at(values, inverse, changes)
    return ids, values / np.bincount(inverse)[:, None]


def normalized(values):
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms <= 1e-12):
        raise ValueError('Cosine comparisons require finite, nonzero response vectors')
    return values / norms


def distance_matrix(values):
    features = normalized(values)
    distance = np.clip(1 - features @ features.T, 0, 2)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    return distance


def hierarchy(distance):
    return linkage(squareform(distance, checks=False), method='average', optimal_ordering=True)


def load_vectors(cfg):
    response = OmegaConf.load(resolve(cfg.response_config))
    source = resolve(response.source)
    output = resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    selected = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    events = pd.read_csv(source / 'psth_bout_events.csv').set_index('event_index')
    baseline_bounds = np.array([response.baseline_start_s, response.baseline_stop_s], dtype=float)
    dt = float(cfg.bin_size_s)
    bins = int(round((response.before_s + response.after_s) / dt))
    if dt <= 0 or not np.isclose(bins * dt, response.before_s + response.after_s):
        raise ValueError('Bin size must evenly divide the response window')
    edges = np.linspace(-response.before_s, response.after_s, bins + 1)
    if not np.isfinite(baseline_bounds).all() or not baseline_bounds[0] < baseline_bounds[1] <= 0:
        raise ValueError('Invalid baseline window')
    saved_rows = pd.read_csv(resolve(response.output) /
                             'finite_drift/bout_onset_trial_psth_baseline_relative_rows.csv')
    with np.load(resolve(response.output) / 'cache/bout_onset_trial_psth.npz') as cached:
        cached_rates = cached['mean_rate_hz']
        cached_edges = cached['bin_edges_s']
    factor = int(round(dt / np.diff(cached_edges)[0]))
    if factor < 1 or not np.allclose(cached_edges[::factor], edges):
        raise ValueError('Requested bins must be exact unions of cached figure bins')
    # The cached condition order comes from the original figure implementation.
    from src.experiments.tuning.lick_timing_clusters import CONDITIONS as cached_conditions
    points, trials, audit = [], [], []
    with Recording(response.recording) as recording:
        metadata = recording.units.set_index('id').loc[units.id]
        keep = np.isfinite(metadata.drift_ptp.to_numpy(float)) & metadata.default_qc.eq(True).fillna(False).to_numpy(bool)
        unit_indices = np.flatnonzero(keep)
        np.testing.assert_array_equal(np.sort(units.iloc[unit_indices].id), np.sort(saved_rows.unit_id.unique()))
        for condition in CONDITIONS:
            for unit_index in unit_indices:
                unit = units.iloc[unit_index]
                rows = selected.loc[selected.unit_index.eq(unit_index) & selected.condition.eq(condition)]
                entry = dict(unit_id=int(unit.id), condition=condition, trials=rows.trial_index.nunique())
                if rows.empty:
                    audit.append(dict(**entry, status='missing family'))
                    continue
                matched = events.loc[rows.event_index]
                np.testing.assert_array_equal(matched.trial_index, rows.trial_index)
                np.testing.assert_array_equal(matched.condition, rows.condition)
                np.testing.assert_array_equal(rows.unit_id, np.full(len(rows), unit.id))
                np.testing.assert_equal(int(metadata.loc[unit.id, 'source_unit_row']), int(unit.source_unit_row))
                onsets = matched.onset_s.to_numpy()
                if np.any(onsets + baseline_bounds[0] < 0):
                    raise ValueError('Baseline extends before recording start')
                spikes = recording.spikes(int(unit.source_unit_row)) - recording.info['origin_s']
                ids, values = trial_vectors(spikes, onsets, rows.trial_index.to_numpy(), edges, baseline_bounds)
                mean = values.mean(axis=0)
                baseline = saved_rows.loc[saved_rows.unit_id.eq(unit.id) & saved_rows.condition.eq(condition), 'baseline_rate_hz'].item()
                expected = cached_rates[cached_conditions.index(condition), unit_index].reshape(bins, factor).mean(axis=1) - baseline
                np.testing.assert_allclose(mean, expected, atol=1e-8)
                if np.linalg.norm(mean) <= 1e-12:
                    audit.append(dict(**entry, status='zero vector'))
                    continue
                audit.append(dict(**entry, status='included'))
                points.append(dict(**entry, region=unit.ccf_acronym, cell_type=unit.label,
                                   rms_change_hz=np.sqrt(np.mean(mean ** 2))))
                trials.append((ids, values))
    pd.DataFrame(audit).to_csv(output / 'response_support.csv', index=False)
    points = pd.DataFrame(points)
    vectors = np.stack([values.mean(axis=0) for _, values in trials])
    times = (edges[:-1] + edges[1:]) / 2
    pd.concat([points, pd.DataFrame(vectors, columns=[f'{t:.2f}s' for t in times])], axis=1).to_csv(
        output / 'response_vectors_hz.csv', index=False)
    # Keep trial vectors for repeatable validation without rereading spike data.
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / 'trial_vectors.npz', values=np.concatenate([v for _, v in trials]),
                        trial_ids=np.concatenate([ids for ids, _ in trials]),
                        response_index=np.repeat(np.arange(len(trials)), [len(ids) for ids, _ in trials]),
                        bin_edges_s=edges)
    return points, vectors, trials, times


def joint_indices(points):
    complete = points.groupby('unit_id').condition.nunique()
    ids = complete.index[complete.eq(len(CONDITIONS))]
    lookup = {(row.unit_id, row.condition): i for i, row in points.iterrows()}
    return np.array([[lookup[(unit, condition)] for condition in CONDITIONS] for unit in ids])


def split_vectors(points, trials, rng):
    """Assign shared trial identities to one half across all neurons in a family."""
    first, second = [], []
    assignments = {}
    for condition in CONDITIONS:
        all_ids = np.unique(np.concatenate([trials[i][0] for i in points.index[points.condition.eq(condition)]]))
        shuffled = rng.permutation(all_ids)
        assignments[condition] = shuffled[:len(shuffled) // 2]
    for i, (ids, values) in enumerate(trials):
        mask = np.isin(ids, assignments[points.iloc[i].condition])
        if not mask.any() or mask.all():
            raise ValueError('Insufficient trial support for independent halves')
        first.append(values[mask].mean(axis=0))
        second.append(values[~mask].mean(axis=0))
    return np.stack(first), np.stack(second)


def fit_analysis(cfg, points, values, name, times):
    output = resolve(cfg.output)
    distance = distance_matrix(values)
    np.testing.assert_allclose(distance, cosine_distances(values), atol=1e-12)
    tree = hierarchy(distance)
    scores = []
    for k in range(int(cfg.cluster_min), min(int(cfg.cluster_max), len(points) - 1) + 1):
        labels = cut_tree(tree, n_clusters=k).ravel()
        scores.append(dict(clusters=k, silhouette=silhouette_score(distance, labels, metric='precomputed'),
                           smallest_cluster=np.bincount(labels).min()))
    scores = pd.DataFrame(scores)
    k = int(scores.loc[scores.silhouette.idxmax(), 'clusters'])
    labels = cut_tree(tree, n_clusters=k).ravel()
    order = leaves_list(tree)
    remap = {old: new + 1 for new, old in enumerate(dict.fromkeys(labels[order]))}
    labels = np.array([remap[label] for label in labels])
    coordinates = UMAP(n_neighbors=min(int(cfg.n_neighbors), len(values) - 1),
                       min_dist=float(cfg.min_dist), metric='cosine', random_state=int(cfg.seed),
                       n_jobs=1).fit_transform(values)
    membership = points.copy()
    membership['cluster'] = labels
    for cut in scores.clusters:
        cut_labels = cut_tree(tree, n_clusters=int(cut)).ravel()
        cut_remap = {old: new + 1 for new, old in enumerate(dict.fromkeys(cut_labels[order]))}
        membership[f'cluster_k{cut}'] = [cut_remap[label] for label in cut_labels]
    membership['umap_1'], membership['umap_2'] = coordinates.T
    membership.to_csv(output / f'{name}_membership.csv', index=False)
    scores.to_csv(output / f'{name}_cluster_scores.csv', index=False)
    keys = ([f'{r.unit_id}:{r.condition}' for r in points.itertuples()] if 'condition' in points
            else points.unit_id.astype(str).tolist())
    pd.DataFrame(distance, index=keys, columns=keys).to_csv(output / f'{name}_cosine_distance.csv')
    pd.DataFrame(tree, columns=['left', 'right', 'distance', 'size']).to_csv(output / f'{name}_linkage.csv', index=False)
    plot_analysis(output, name, membership, values, distance, tree, times, scores)
    if name == 'families':
        plot_cut_comparison(output, values, tree, times, scores)
    print(f'{name}: {len(points)} vectors; selected K={k}; silhouette={scores.silhouette.max():.3f}', flush=True)
    return k


def validate(cfg, points, trials, joint, cluster_counts):
    rng = np.random.default_rng(int(cfg.seed))
    scores, response_reliability = [], []
    for repeat in range(int(cfg.split_repeats)):
        first, second = split_vectors(points, trials, rng)
        similarities = np.sum(normalized(first) * normalized(second), axis=1)
        response_reliability.append(similarities)
        for name, a, b in [('families', first, second),
                           ('joint', first[joint].reshape(len(joint), -1), second[joint].reshape(len(joint), -1))]:
            da, db = distance_matrix(a), distance_matrix(b)
            ha, hb = hierarchy(da), hierarchy(db)
            cross = np.clip(normalized(a) @ normalized(b).T, -1, 1)
            same = np.diag(cross)
            cross_without_self = cross.copy()
            np.fill_diagonal(cross_without_self, -np.inf)
            for k in range(int(cfg.cluster_min), min(int(cfg.cluster_max), len(a) - 1) + 1):
                la, lb = cut_tree(ha, n_clusters=k).ravel(), cut_tree(hb, n_clusters=k).ravel()
                scores.append(dict(repeat=repeat, representation=name, clusters=k, selected_k=k == cluster_counts[name],
                                   median_same_response_cosine=np.median(same),
                                   median_other_response_cosine=np.median(cross[~np.eye(len(a), dtype=bool)]),
                                   self_top1_fraction=np.mean(np.argmax(cross, axis=1) == np.arange(len(a))),
                                   median_self_percentile=np.median(np.mean(cross_without_self < same[:, None], axis=1)),
                                   cluster_split_ari=adjusted_rand_score(la, lb),
                                   heldout_silhouette=silhouette_score(db, la, metric='precomputed')))
    reliability = points.copy()
    reliability['median_split_cosine'] = np.median(response_reliability, axis=0)
    reliability['p10_split_cosine'] = np.quantile(response_reliability, .1, axis=0)
    reliability.to_csv(resolve(cfg.output) / 'response_reliability.csv', index=False)
    scores = pd.DataFrame(scores)
    scores.to_csv(resolve(cfg.output) / 'split_validation.csv', index=False)
    plot_validation(resolve(cfg.output), reliability, scores)
    print(scores.loc[scores.selected_k].groupby('representation').mean(numeric_only=True).to_string(), flush=True)


def run(cfg):
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    points, values, trials, times = load_vectors(cfg)
    joint = joint_indices(points)
    if len(joint) < 4:
        raise ValueError('Too few neurons with four supported families for joint comparison')
    joint_points = points.iloc[joint[:, 0]][['unit_id', 'region', 'cell_type']].reset_index(drop=True)
    joint_values = values[joint].reshape(len(joint), -1)
    columns = [f'{condition}:{t:.2f}s' for condition in CONDITIONS for t in times]
    pd.concat([joint_points, pd.DataFrame(joint_values, columns=columns)], axis=1).to_csv(
        output / 'joint_vectors_hz.csv', index=False)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        counts = {'families': fit_analysis(cfg, points, values, 'families', times),
                  'joint': fit_analysis(cfg, joint_points, joint_values, 'joint', times)}
        for condition in CONDITIONS:
            mask = points.condition.eq(condition)
            keys = points.loc[mask, 'unit_id'].to_numpy()
            pd.DataFrame(distance_matrix(values[mask]), index=keys, columns=keys).to_csv(
                output / f'{condition}_cosine_distance.csv')
        validate(cfg, points, trials, joint, counts)
    print(output, flush=True)
