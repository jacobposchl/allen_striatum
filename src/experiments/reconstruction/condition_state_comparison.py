"""Cluster local latent averages; evaluate leave-group-out observed templates."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.condition_neuron_states import CONDITIONS, condition_groups
from src.experiments.reconstruction.neuron_states import canonical_labels
from src.experiments.reconstruction.response_family_scores import response_scores


def cosine_distance(vectors):
    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms <= 0):
        raise ValueError('Cosine distances require finite nonzero latent vectors')
    normalized = vectors / norms[:, None]
    distance = np.clip(1-normalized@normalized.T, 0, 2)
    distance = (distance+distance.T)/2
    np.fill_diagonal(distance, 0)
    return distance


def cluster_matrix(distance, counts, methods, bandwidth, seed):
    """Use the matrix as pairwise relationships, not as rows of features."""
    result = {}
    for method in methods:
        if method in ('ward', 'average'):
            dissimilarity = np.sqrt(2*distance) if method == 'ward' else distance
            tree = linkage(squareform(dissimilarity, checks=False), method=method)
            cuts = cut_tree(tree, n_clusters=counts).T
            for k, labels in zip(counts, cuts):
                result[method, k] = canonical_labels(labels)
        elif method == 'spectral':
            affinity = np.exp(-distance/bandwidth)
            np.fill_diagonal(affinity, 0)
            for k in counts:
                labels = SpectralClustering(n_clusters=k, n_components=k,
                    affinity='precomputed', assign_labels='cluster_qr', eigen_solver='arpack',
                    random_state=seed).fit_predict(affinity)
                result[method, k] = canonical_labels(labels)
        else:
            raise ValueError(f'Unsupported method: {method}')
    for (method, k), labels in result.items():
        if len(np.unique(labels)) != k:
            raise ValueError(f'{method} produced fewer than {k} groups')
    return result


def excluded_templates(observed, weights, labels):
    """Templates weight each original trial equally and exclude the entire query group."""
    observed, weights = np.asarray(observed, float), np.asarray(weights, float)
    predictions = np.full_like(observed, np.nan)
    templates = {}
    sizes = np.zeros(len(labels), dtype=int)
    for label in np.unique(labels):
        keep = labels == label
        total = (observed[keep]*weights[keep, None]).sum(0)
        weight = weights[keep].sum()
        templates[int(label)] = total/weight
        remaining = weight-weights[keep]
        predictions[keep] = np.divide(total-observed[keep]*weights[keep, None],
            remaining[:, None], out=np.full_like(observed[keep], np.nan), where=remaining[:, None] > 0)
        sizes[keep] = keep.sum()
    return predictions, templates, sizes


def aggregate(values, mask=None):
    keep = np.isfinite(values)
    if mask is not None:
        keep &= mask
    return (float(np.mean(values[keep])), float(np.median(values[keep]))) if keep.any() else (np.nan, np.nan)


def run(cfg):
    from src.experiments.reconstruction.condition_state_comparison_plots import plot_comparison
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    if cfg.trials_per_group != 3 or cfg.spectral_bandwidth != 'median_cosine_distance':
        raise ValueError('This comparison uses the agreed three-trial groups and median cosine bandwidth')
    if cfg.example_k not in cfg.cluster_counts:
        raise ValueError('example_k must be one of cluster_counts')
    torch.set_num_threads(cfg.cpu_threads)
    threadpool_limits(cfg.cpu_threads)
    checkpoint = load_checkpoint(source/'checkpoint_best.pt')
    directory = source/'recordings'/checkpoint['recording']
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    matching = np.flatnonzero(units.id.eq(cfg.unit_id))
    if len(matching) != 1:
        raise ValueError(f'Expected one unit {cfg.unit_id}')
    unit_index = int(matching[0])
    static, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, static, states, cfg)
    order = np.argsort(trials.onset_s, kind='stable')
    trials = trials.iloc[order].reset_index(drop=True)
    vectors = joint[order, unit_index]
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][order, unit_index].reshape(len(trials), 35, 5).sum(-1).astype(float)
    metrics, scores_out, stability_out, templates_out, group_rows = [], [], [], [], []
    panels, cache = {}, {}
    started = time.monotonic()
    for condition_index, condition in enumerate(CONDITIONS):
        groups = condition_groups(trials, condition, cfg.trials_per_group)
        ks = [int(k) for k in cfg.cluster_counts if k < len(groups)]
        observed = np.stack([counts[g].mean(0) for g in groups])
        group_vectors = np.stack([vectors[g].mean(0) for g in groups])
        weights = np.array([len(g) for g in groups])
        distance = cosine_distance(group_vectors)
        bandwidth = float(np.median(distance[np.triu_indices(len(groups), 1)]))
        if bandwidth <= 0:
            raise ValueError('Degenerate matrix has no positive spectral bandwidth')
        fits = cluster_matrix(distance, ks, cfg.methods, bandwidth, cfg.seed)
        baseline, _, _ = excluded_templates(observed, weights, np.ones(len(groups), int))
        baseline_scores = response_scores(observed, baseline)
        state_results = {}
        for (method, k), labels in fits.items():
            prediction, templates, sizes = excluded_templates(observed, weights, labels)
            scores = response_scores(observed, prediction)
            state_results[method, k] = dict(labels=labels, prediction=prediction, templates=templates,
                                           sizes=sizes, scores=scores, ari=[])
        rng = np.random.default_rng(cfg.seed+condition_index)
        for repeat in range(cfg.bootstrap_repeats):
            resampled = np.stack([vectors[rng.choice(g, len(g), replace=True)].mean(0) for g in groups])
            bootstrap_fits = cluster_matrix(cosine_distance(resampled), ks, cfg.methods, bandwidth, cfg.seed)
            for key, labels in bootstrap_fits.items():
                result = state_results[key]
                ari = float(adjusted_rand_score(result['labels'], labels))
                result['ari'].append(ari)
                stability_out.append(dict(condition=condition, method=key[0], k=key[1], repeat=repeat+1, ari=ari))
            if (repeat+1) % 10 == 0:
                print(f'{condition}: {repeat+1}/{cfg.bootstrap_repeats} resamples · {time.monotonic()-started:.0f}s', flush=True)
        for k in ks:
            common = {metric: np.logical_and.reduce([np.isfinite(state_results[m, k]['scores'][metric])
                        for m in cfg.methods]) & np.isfinite(baseline_scores[metric]) for metric in ('r', 'r2')}
            for method in cfg.methods:
                result = state_results[method, k]
                row = dict(condition=condition, method=method, k=k, groups=len(groups),
                           min_state_groups=int(result['sizes'].min()), singleton_groups=int((result['sizes']==1).sum()),
                           ari_mean=np.mean(result['ari']), ari_p10=np.quantile(result['ari'], .1),
                           ari_p90=np.quantile(result['ari'], .9), spectral_bandwidth=bandwidth)
                for metric, values in result['scores'].items():
                    row[f'mean_{metric}'], row[f'median_{metric}'] = aggregate(values)
                    row[f'coverage_{metric}'] = float(np.isfinite(values).mean())
                    row[f'common_groups_{metric}'] = int(common[metric].sum())
                    row[f'common_mean_{metric}'], row[f'common_median_{metric}'] = aggregate(values, common[metric])
                    row[f'baseline_common_mean_{metric}'], row[f'baseline_common_median_{metric}'] = aggregate(baseline_scores[metric], common[metric])
                    row[f'common_mean_delta_{metric}'], row[f'common_median_delta_{metric}'] = aggregate(values-baseline_scores[metric], common[metric])
                metrics.append(row)
                for group_index in range(len(groups)):
                    scores_out.append(dict(condition=condition, method=method, k=k, group=group_index+1,
                        state=int(result['labels'][group_index]), state_groups=int(result['sizes'][group_index]),
                        trials=int(weights[group_index]),
                        r=result['scores']['r'][group_index], r2=result['scores']['r2'][group_index],
                        baseline_r=baseline_scores['r'][group_index], baseline_r2=baseline_scores['r2'][group_index],
                        common_r=bool(common['r'][group_index]), common_r2=bool(common['r2'][group_index])))
                for label, curve in result['templates'].items():
                    for time_bin, value in enumerate(curve):
                        templates_out.append(dict(condition=condition, method=method, k=k, state=label,
                            time_s=-.45+.1*time_bin, mean_spikes=value,
                            groups=int((result['labels']==label).sum()),
                            trials=int(weights[result['labels']==label].sum())))
                cache[f'{condition}_{method}_k{k}_labels'] = result['labels']
                cache[f'{condition}_{method}_k{k}_predicted'] = result['prediction']
        for group_index, g in enumerate(groups, 1):
            for t in g:
                group_rows.append(dict(condition=condition, group=group_index,
                    trial=int(trials.iloc[t].stored_trial_index)+1, minute=float(trials.iloc[t].onset_s/60)))
        cache[f'{condition}_observed'] = observed
        cache[f'{condition}_cosine_similarity'] = 1-distance
        cache[f'{condition}_weights'] = weights
        panels[condition] = dict(observed=observed, results=state_results, baseline=baseline, weights=weights)
    summary = pd.DataFrame(metrics)
    for name, rows in [('summary', metrics), ('group_scores', scores_out), ('resampling_stability', stability_out),
                       ('response_templates', templates_out), ('trial_groups', group_rows)]:
        pd.DataFrame(rows).to_csv(output/f'{name}.csv', index=False)
    np.savez_compressed(output/'cache/response_comparison.npz', **cache)
    cfg.method = ('Unit-specific, within-condition disjoint chronological three-trial groups; final partial '
        'group retained. Original 256D joint vectors averaged per group, cosine distance D=1-S. Ward uses '
        'sqrt(2D), average linkage uses D, spectral uses full affinity exp(-D/median(D_offdiag)), zero diagonal '
        'and deterministic cluster_qr assignment. Bandwidth fixed at original-condition value for bootstrap. '
        'No UMAP clustering. Explicit K=2..10; no silhouette-based rejection. Templates average original '
        '100-ms observed counts with equal trial weights. Query group completely excluded from its template '
        'and condition-mean baseline. Full -0.5..3s, no time smoothing, normalization, gain, offset or time-shift '
        'fitting. Flat observed curves have undefined r and R2; constant templates have undefined r. Singleton '
        'clusters cannot be scored. Metrics include own support and common support across methods at each K; '
        'common support can change across K. Each scored group has equal weight. Bootstrap resamples original '
        'trials within each fixed group, recomputes latent means and refits at fixed K; ARI compares with original '
        'memberships. This is posthoc template fidelity and conditional clustering stability, not independent '
        'model generalization or validation of a discrete biological state count. K=3 examples chosen before scoring.')
    OmegaConf.save(cfg, output/'config.yaml')
    plot_comparison(output, summary, panels, cfg)
    print(output.resolve(), flush=True)
