"""Compare neuron-distance matrices across dynamically similar and lag-matched random trials."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.neuron_geometry_data import prepare

METRICS = ['matrix_rmse', 'pattern_distance', 'residual_pattern_distance']


def neuron_geometry(embeddings, fit):
    """Return trial dissimilarities from upper triangles, with unit order fixed across trials."""
    n = len(embeddings)
    triangle = np.triu_indices(embeddings.shape[2], 1)
    distances = {name: np.empty((2, n, n)) for name in METRICS}
    means, scales = [], []
    for phase in range(2):
        vectors = embeddings[:, phase].astype(np.float64)
        vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
        matrices = 1 - vectors @ vectors.swapaxes(-1, -2)
        values = matrices[:, triangle[0], triangle[1]]
        means.append(values.mean(1))
        scales.append(values.std(1))
        norms = np.mean(values**2, axis=1)
        mse = norms[:, None] + norms[None, :] - 2 * (values @ values.T) / values.shape[1]
        distances['matrix_rmse'][phase] = np.sqrt(np.maximum(mse, 0))
        for name, array in [('pattern_distance', values),
                            ('residual_pattern_distance', values - values[fit].mean(0))]:
            centered = array - array.mean(1, keepdims=True)
            lengths = np.linalg.norm(centered, axis=1, keepdims=True)
            if np.any(lengths < 1e-12):
                raise ValueError('Undefined neuron geometry correlation for a constant matrix')
            normalized = centered / lengths
            distances[name][phase] = np.clip(1 - normalized @ normalized.T, 0, 2)
        for distance in distances.values():
            np.fill_diagonal(distance[phase], 0)
    return distances, np.stack(means, 1), np.stack(scales, 1)


def graphs(table, selector, scope, cfg):
    """Select neighbors and the exact expected random-trial weights at their signed time lags."""
    times = table.goCue_start_time.to_numpy()
    query = np.arange(len(table)) if scope == 'all_trials' else np.flatnonzero(table.partition.eq('test'))
    reference = np.ones(len(table), bool) if scope == 'all_trials' else table.partition.eq('train').to_numpy()
    lag = times[None, :] - times[query, None]
    eligible = (abs(lag) >= cfg.minimum_trial_gap_s) & (abs(lag) <= cfg.maximum_trial_gap_s) & reference[None]
    if np.any(eligible.sum(1) < cfg.neighbors):
        raise ValueError('Insufficient eligible training trials for the requested neighbor count')
    neighbors = np.argsort(np.where(eligible, selector[query], np.inf), axis=1, kind='stable')[:, :cfg.neighbors]
    # Match earlier/later direction and absolute lag in 60-second bins. The random
    # pool includes selected neighbors: overlap is legitimate under random sampling.
    bins = np.sign(lag).astype(int) * (np.floor(abs(lag) / cfg.lag_match_bin_s).astype(int) + 1)
    weights = np.zeros(eligible.shape, float)
    for row, selected in enumerate(neighbors):
        for index in selected:
            pool = eligible[row] & (bins[row] == bins[row, index])
            weights[row, pool] += 1 / (cfg.neighbors * pool.sum())
    if not np.allclose(weights.sum(1), 1):
        raise ValueError('Random-reference weights must sum to one')
    return query, neighbors, weights, eligible, bins


def empirical_rank_control(values, fit):
    reference = np.sort(values[fit], axis=0)
    return np.column_stack([(np.searchsorted(reference[:, j], values[:, j], side='left')
                             + np.searchsorted(reference[:, j], values[:, j], side='right')) / (2*len(reference))
                            for j in range(values.shape[1])])


def silence_diagnostic(table, embeddings, rates, output):
    """Identify distance-zero clusters caused by identical all-zero spike windows."""
    normalized = embeddings.astype(float)
    normalized /= np.linalg.norm(normalized, axis=-1, keepdims=True)
    rows = []
    for phase, name in enumerate(['pre', 'post']):
        silent = rates[:, phase] == 0
        for i in range(len(table)):
            values = normalized[i, phase, silent[i]]
            maximum = np.max(1 - values @ values.T) if len(values) > 1 else np.nan
            rows.append(dict(stored_trial_index=int(table.stored_trial_index.iloc[i]), phase=name,
                             silent_units=int(silent[i].sum()), units=embeddings.shape[2],
                             silent_fraction=silent[i].mean(), maximum_silent_pair_distance=maximum))
    pd.DataFrame(rows).to_csv(output / 'silent_unit_diagnostic.csv', index=False)


def bootstrap_reduction(observed, baseline, groups, cfg):
    blocks = np.unique(groups)
    sums = np.array([[observed[groups == b].sum(), baseline[groups == b].sum()] for b in blocks])
    rng = np.random.default_rng(cfg.seed)
    weights = rng.multinomial(len(blocks), np.ones(len(blocks))/len(blocks), cfg.bootstrap_repeats)
    totals = weights @ sums
    if np.any(totals[:, 1] <= 0):
        raise ValueError('Random matrix discrepancy must be positive')
    return np.quantile(1 - totals[:, 0]/totals[:, 1], [.025, .975])


def run(cfg):
    require_compute()
    if min(cfg.neighbors, cfg.lag_match_bin_s, cfg.bootstrap_repeats, cfg.bootstrap_block_s) <= 0:
        raise ValueError('Positive neighbor count, matching interval, and bootstrap settings required')
    table, units, saved = prepare(cfg)
    output = Path(cfg.output)
    cache = output / 'cache'
    with np.load(cache / 'behavior_controls.npz') as control:
        rates, speed = control['rates'], control['speed']
    fit = np.flatnonzero(table.partition.eq('train'))
    selectors, geometries, geometry_stats = {}, {}, []
    for model in ['trained', 'untrained']:
        for subset in ['full', 'half_0', 'half_1']:
            key = f'{model}_{subset}'
            print(f'Computing neuron-distance geometry: {key}', flush=True)
            with np.load(cache / f'{key}.npz') as arrays:
                dynamic, embeddings = arrays['dynamic'], arrays['embedding']
            selectors[key] = pairwise_distances(dynamic.reshape(len(table), -1), metric='cosine')
            distances, means, scales = neuron_geometry(embeddings, fit)
            geometries[key] = distances
            if key == 'trained_full':
                silence_diagnostic(table, embeddings, rates, output)
            for i in range(len(table)):
                for phase, name in enumerate(['pre', 'post']):
                    geometry_stats.append(dict(representation=key, stored_trial_index=int(table.stored_trial_index.iloc[i]),
                                               phase=name, mean_neuron_distance=means[i, phase], sd_neuron_distance=scales[i, phase]))
            del embeddings
    pd.DataFrame(geometry_stats).to_csv(output / 'matrix_statistics.csv', index=False)
    np.savez_compressed(cache / 'trial_geometry_distances.npz',
                        **{f'{key}__{metric}': value for key, item in geometries.items() for metric, value in item.items()})
    for subset in ['full', 'half_0', 'half_1']:
        indices = np.arange(len(units)) if subset == 'full' else np.flatnonzero(units.neuron_half.eq(int(subset[-1])))
        values = np.column_stack([rates[:, :, indices].mean(-1), speed])
        selectors[f'rate_speed_{subset}'] = pairwise_distances(empirical_rank_control(values, fit))
    methods = dict(
        trained_same=[('trained_full', 'trained_full')],
        trained_separate=[('trained_half_0', 'trained_half_1'), ('trained_half_1', 'trained_half_0')],
        untrained_same=[('untrained_full', 'untrained_full')],
        untrained_separate=[('untrained_half_0', 'untrained_half_1'), ('untrained_half_1', 'untrained_half_0')],
        rate_speed_same=[('rate_speed_full', 'trained_full')],
        rate_speed_separate=[('rate_speed_half_0', 'trained_half_1'), ('rate_speed_half_1', 'trained_half_0')],
    )
    summaries, query_rows, edge_rows, comparisons = [], [], [], []
    scores_by_method = {}
    for scope in ['all_trials', 'test_to_train']:
        for method, directions in methods.items():
            direction_scores = []
            for selector, target in directions:
                query, neighbors, weights, eligible, bins = graphs(table, selectors[selector], scope, cfg)
                edge_rows.extend(dict(scope=scope, method=method, selector=selector, target=target,
                                      query_trial=int(table.stored_trial_index.iloc[q]),
                                      neighbor_trial=int(table.stored_trial_index.iloc[j]), rank=rank+1,
                                      lag_s=float(table.goCue_start_time.iloc[j]-table.goCue_start_time.iloc[q]))
                                 for q, js in zip(query, neighbors) for rank, j in enumerate(js))
                one_direction = {}
                for metric, phase_distances in geometries[target].items():
                    combined = (np.sqrt(np.mean(phase_distances**2, axis=0)) if metric == 'matrix_rmse'
                                else phase_distances.mean(0))
                    for phase, distance in [('both', combined), ('pre', phase_distances[0]), ('post', phase_distances[1])]:
                        observed = distance[query[:, None], neighbors].mean(1)
                        baseline = (distance[query] * weights).sum(1)
                        one_direction[(metric, phase)] = np.column_stack([observed, baseline])
                direction_scores.append(one_direction)
            groups = (np.floor(table.goCue_start_time.to_numpy()[query] / cfg.bootstrap_block_s).astype(int)
                      if scope == 'all_trials' else table.temporal_block.to_numpy()[query])
            for metric, phase in direction_scores[0]:
                values = np.mean([item[(metric, phase)] for item in direction_scores], axis=0)
                observed, baseline = values.T
                scores_by_method[(scope, method, metric, phase)] = (query, values, groups)
                low, high = bootstrap_reduction(observed, baseline, groups, cfg)
                summaries.append(dict(scope=scope, method=method, metric=metric, phase=phase, queries=len(query),
                                      neighbor_discrepancy=observed.mean(), random_discrepancy=baseline.mean(),
                                      reduction=1-observed.sum()/baseline.sum(), ci_low=low, ci_high=high))
                query_rows.extend(dict(scope=scope, method=method, metric=metric, phase=phase,
                                       stored_trial_index=int(table.stored_trial_index.iloc[q]),
                                       neighbor_discrepancy=a, random_discrepancy=b)
                                  for q, (a, b) in zip(query, values))
            print(f'Matrix recurrence: {scope}, {method}', flush=True)
        # Compare trained state matching with a rate/speed graph on the same target matrices.
        for layout in ['same', 'separate']:
            for metric in METRICS:
                query, latent, groups = scores_by_method[(scope, f'trained_{layout}', metric, 'both')]
                _, control, _ = scores_by_method[(scope, f'rate_speed_{layout}', metric, 'both')]
                low, high = bootstrap_reduction(latent[:, 0], control[:, 0], groups, cfg)
                comparisons.append(dict(scope=scope, layout=layout, metric=metric,
                                        reduction_vs_rate_speed=1-latent[:, 0].sum()/control[:, 0].sum(),
                                        ci_low=low, ci_high=high))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'matrix_recurrence_summary.csv', index=False)
    pd.DataFrame(query_rows).to_csv(output / 'query_discrepancies.csv', index=False)
    pd.DataFrame(edge_rows).to_csv(output / 'trial_neighbors.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output / 'rate_speed_comparisons.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_sha256=saved.checkpoint_sha256, source_identity=saved.source_identity,
                    extraction_sha256=sha256(cache / 'extraction.yaml'),
                    selection='Cosine distance on concatenated pre/post 32D states; 10 neighbors 2-10 minutes apart',
                    neuron_geometry='Cosine distances of 128D per-neuron pooled embeddings BEFORE projector; aligned upper triangles, no diagonal',
                    matrix_rmse='RMS entrywise change across both phase matrices; average across neighbor trials',
                    pattern_distance='1 minus Pearson correlation across neuron pairs; phases compared separately then averaged',
                    residual_pattern_distance='As pattern distance, after subtracting each neuron pair\'s encoder-training mean distance, separately by phase',
                    random='Exact expected discrepancy of random references matched to each selected neighbor by signed 60-s lag bin; includes possible overlap with selected neighbors',
                    splits='Primary: 88 original test queries vs 301 encoder-training references; descriptive: all 523 queries/references',
                    neuron_halves='CP/ACB and SUA/MUA stratified split; separate forward passes for selectors and matrix targets; average both directions; neurons are not withheld from original model training',
                    silent_neurons='Retained as requested; identical all-zero inputs yield identical neuron embeddings. Large zero-distance groups need not be functional assemblies.',
                    uncertainty='95% pointwise query-block bootstrap conditional on the fixed reference pool and trained encoder; not independent replication or a confirmatory significance test')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.neuron_geometry_plots import plot_results
    plot_results(table, units, summary, selectors, cfg, output)
    print(summary.loc[summary.scope.eq('test_to_train') & summary.phase.eq('both'),
                      ['method', 'metric', 'reduction', 'ci_low', 'ci_high']].round(4).to_string(index=False))
    print(f'Saved neuron geometry recurrence: {output}', flush=True)
