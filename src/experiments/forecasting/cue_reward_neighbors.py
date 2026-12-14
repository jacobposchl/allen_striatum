"""Local label enrichment with eligible-pool chance and serial-dependence checks."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute

TARGETS = {
    'past10_reward_count': 'Previous-ten reward count',
    'reward_probabilityL': 'Left spout probability',
    'reward_probabilityR': 'Right spout probability',
    'chosen_spout_probability': 'Chosen spout probability',
    'choice': 'Left versus right choice',
    'reward': 'Rewarded versus unrewarded',
    'choice_reward': 'Choice × reward: four labels',
}
SPACES = {'dynamic': 'Original 64D', 'umap': 'Displayed UMAP',
          'untrained_dynamic': 'Untrained 64D', 'time': 'Time only'}


def neighbor_graph(distance, table, scope, exclusion, maximum_k):
    """Labels never select neighbors; trial IDs implement an inclusive temporal exclusion."""
    queries = np.arange(len(table)) if scope == 'all_trials' else np.flatnonzero(table.partition.eq('test'))
    references = np.ones(len(table), bool) if scope == 'all_trials' else table.partition.eq('probe').to_numpy()
    trial_ids = table.stored_trial_index.to_numpy()
    eligible = references[None, :] & (abs(trial_ids[queries, None] - trial_ids[None, :]) > exclusion)
    if eligible.sum(axis=1).min() < maximum_k:
        raise ValueError('Too few eligible references for the requested neighbor count')
    distances = np.where(eligible, distance[queries], np.inf)
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :maximum_k]
    return queries, eligible, nearest


def enrichment(similarity, queries, eligible, nearest, k):
    """Ratio of mean neighbor agreement to mean agreement with uniform eligible references."""
    observed = similarity[queries[:, None], nearest[:, :k]].mean(axis=1)
    chance = np.sum(similarity[queries] * eligible, axis=1) / eligible.sum(axis=1)
    return observed, chance


def bootstrap_ratio(observed, chance, groups, repeats, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    group_rows = {group: np.flatnonzero(groups == group) for group in unique}
    values = []
    for _ in range(repeats):
        rows = np.concatenate([group_rows[group] for group in rng.choice(unique, len(unique), replace=True)])
        baseline = chance[rows].mean()
        if baseline > 0:
            values.append(observed[rows].mean() / baseline)
    if not values:
        raise ValueError('No bootstrap samples with nonzero chance')
    return np.quantile(values, [.025, .975])



def summarize_labels(queries):
    """Retain per-label agreement so common probabilities cannot hide minority-label grouping."""
    keys = ['target', 'tolerance', 'space', 'scope', 'excluded_trial_distance', 'neighbors', 'query_label']
    summary = queries.groupby(keys, as_index=False).agg(
        query_trials=('query_trial_index', 'size'), observed_agreement=('observed_agreement', 'mean'),
        chance_agreement=('chance_agreement', 'mean'))
    summary['enrichment'] = summary.observed_agreement / summary.chance_agreement.replace(0, np.nan)
    return summary


def run(cfg):
    require_compute()
    ks = sorted(set(int(k) for k in cfg.neighbors))
    primary = int(cfg.primary_neighbors)
    if min(ks) < 1 or primary not in ks or min(cfg.exclude_trial_distances) < 0 or cfg.bootstrap_repeats < 1:
        raise ValueError('Invalid neighbor or uncertainty settings')
    targets = {name: TARGETS[name] for name in cfg.targets}
    if not targets:
        raise ValueError('At least one target is required')
    source, output = Path(cfg.source), Path(cfg.output)
    original = pd.read_csv(source / 'coordinates.csv')
    table = pd.read_csv(source / cfg.coordinates)
    keys = ['stored_trial_index', 'partition', 'temporal_block', 'umap_1', 'umap_2']
    if not original[keys].equals(table[keys]) or table.stored_trial_index.duplicated().any():
        raise ValueError('Trial feature/coordinate alignment differs')
    with np.load(source / 'trial_features.npz') as saved:
        representations = {name: saved[name] for name in ['dynamic', 'untrained_dynamic']}
    representations.update(umap=table[['umap_1', 'umap_2']].to_numpy(), time=table[['goCue_start_time']].to_numpy())
    if any(len(x) != len(table) or not np.isfinite(x).all() for x in representations.values()):
        raise ValueError('Invalid feature arrays')
    # Cosine matches the input metric of the displayed UMAP; do not refit feature scaling.
    distances = {name: pairwise_distances(values, metric='cosine' if 'dynamic' in name else 'euclidean')
                 for name, values in representations.items()}
    output.mkdir(parents=True, exist_ok=False)
    scores, per_trial, null_scores, edge_tables = [], [], [], []
    for target in targets:
        valid = np.flatnonzero(table[target].notna())
        subset = table.iloc[valid].reset_index(drop=True)
        labels = subset[target].to_numpy(float)
        graphs = {}
        for space, distance in distances.items():
            selected = distance[np.ix_(valid, valid)]
            for scope in ['all_trials', 'held_out']:
                for exclusion in cfg.exclude_trial_distances:
                    key = (space, scope, int(exclusion))
                    graphs[key] = neighbor_graph(selected, subset, scope, int(exclusion), max(ks))
                    queries, _, nearest = graphs[key]
                    edge_tables.append(pd.DataFrame(dict(
                        target=target, space=space, scope=scope, excluded_trial_distance=int(exclusion),
                        query_trial_index=np.repeat(subset.stored_trial_index.to_numpy()[queries], max(ks)),
                        neighbor_trial_index=subset.stored_trial_index.to_numpy()[nearest].ravel(),
                        rank=np.tile(np.arange(1, max(ks) + 1), len(queries)))))
        for tolerance in ([0., 1.] if target == 'past10_reward_count' else [0.]):
            similarity = abs(labels[:, None] - labels[None, :]) <= tolerance + 1e-8
            target_rows = {}
            for key, (queries, eligible, nearest) in graphs.items():
                space, scope, exclusion = key
                # Ten fixed chronological blocks, including rows that were boundary gaps in the probe split.
                groups = np.minimum((subset.goCue_start_time.to_numpy()[queries] - table.goCue_start_time.min()) /
                                    (table.goCue_start_time.max() - table.goCue_start_time.min()) * 10, 9).astype(int)
                for k in ks:
                    observed, chance = enrichment(similarity, queries, eligible, nearest, k)
                    ratio = observed.mean() / chance.mean()
                    row = dict(target=target, tolerance=tolerance, space=space, scope=scope,
                               excluded_trial_distance=exclusion, neighbors=k, query_trials=len(queries),
                               observed_agreement=observed.mean(), chance_agreement=chance.mean(),
                               enrichment=ratio, normalized_excess=(observed.mean()-chance.mean())/(1-chance.mean()))
                    if k == primary:
                        ci = bootstrap_ratio(observed, chance, groups, cfg.bootstrap_repeats, cfg.seed)
                        row.update(enrichment_ci_low=ci[0], enrichment_ci_high=ci[1])
                        target_rows[key] = row
                        per_trial.append(pd.DataFrame(dict(
                            target=target, tolerance=tolerance, space=space, scope=scope,
                            excluded_trial_distance=exclusion, neighbors=k,
                            query_trial_index=subset.stored_trial_index.to_numpy()[queries], query_label=labels[queries],
                            observed_agreement=observed, chance_agreement=chance)))
                    scores.append(row)
            # Rotate labels on the ordered valid-trial sequence. This retains label runs and prevalence,
            # but the sequence has gaps where labels were missing; it is an exploratory serial null.
            shifts = {key: [] for key in graphs}
            for shift in range(1, len(labels)):
                shifted = np.roll(labels, shift)
                shifted_similarity = abs(shifted[:, None] - shifted[None, :]) <= tolerance + 1e-8
                for key, (queries, eligible, nearest) in graphs.items():
                    observed, chance = enrichment(shifted_similarity, queries, eligible, nearest, primary)
                    ratio = observed.mean() / chance.mean()
                    shifts[key].append(ratio)
                    space, scope, exclusion = key
                    null_scores.append(dict(target=target, tolerance=tolerance, space=space, scope=scope,
                                            excluded_trial_distance=exclusion, shift=shift, enrichment=ratio))
            for key, values in shifts.items():
                row = target_rows[key]
                row.update(shift_null_low=np.quantile(values, .025), shift_null_high=np.quantile(values, .975),
                           shift_null_mean=np.mean(values), shift_p=(1+np.sum(np.asarray(values) >= row['enrichment'] - 1e-12))/(len(values)+1),
                           shifts=len(values))
            print(f'{TARGETS[target]}, tolerance={tolerance:g}: computed all spaces, scopes, exclusions, and temporal shifts', flush=True)
    scores = pd.DataFrame(scores)
    # Correct across all primary-k tests, including sensitivity definitions and controls.
    primary_rows = scores.index[scores.neighbors.eq(primary)]
    p = scores.loc[primary_rows, 'shift_p'].to_numpy()
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
    scores.loc[primary_rows[order], 'shift_q_bh'] = adjusted
    scores.to_csv(output / 'enrichment_scores.csv', index=False)
    queries = pd.concat(per_trial, ignore_index=True)
    queries.to_csv(output / 'query_agreement.csv', index=False)
    per_label = summarize_labels(queries)
    saved_settings = OmegaConf.load(source / 'config.yaml')
    label_mapping = {name: list(saved_settings.label_mapping[name]) for name in targets
                     if name in saved_settings.label_mapping}
    per_label['label_name'] = [label_mapping[row.target][int(row.query_label)]
                              if row.target in label_mapping else str(row.query_label)
                              for row in per_label.itertuples()]
    per_label.to_csv(output / 'per_label_enrichment.csv', index=False)
    pd.concat(edge_tables, ignore_index=True).to_csv(output / 'neighbors.csv', index=False)
    pd.DataFrame(null_scores).to_csv(output / 'temporal_shift_null.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(targets=targets, spaces=SPACES, label_mapping=label_mapping,
                    source_coordinates_sha256=sha256(source / cfg.coordinates),
                    source_features_sha256=sha256(source / 'trial_features.npz'),
                    baseline='Each query draws uniformly from its eligible reference pool; enrichment = mean observed agreement / mean eligible-pool agreement. Chance = 1.',
                    label_similarity='Exact label match; previous-ten reward count additionally uses a ±1 sensitivity as its primary display when included.',
                    scopes='All trials: leave-self-out on the plotted cohort. Held out: test queries and probe-fit references only. UMAP was fit to all points, so its held-out score is descriptive/transductive.',
                    exclusion='Reject neighbors with original trial-index distance <= threshold. Ten-trial exclusion removes overlapping history windows.',
                    uncertainty='95% query temporal-block bootstrap, conditional on the reference graph; ten equal-duration blocks.',
                    null='All nonzero circular shifts along each target-valid trial sequence; preserves runs in retained order, not original missing-trial spacing. Exploratory stationarity assumption; BH across all primary-k comparisons, including controls and sensitivity definitions.',
                    interpretation='Local label enrichment is not prediction accuracy or evidence of causal encoding. Time-only neighbors quantify temporal organization.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.cue_reward_neighbor_plots import plot_results
    plot_results(scores, output, primary, targets)
    print(f'Saved nearest-neighbor enrichment: {output}', flush=True)
