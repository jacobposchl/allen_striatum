"""Group partially observed lag trajectories and find reference-unit neighbors."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def lag_distances(values, minimum_shared, maximum_lag):
    """RMS timing differences over shared observed windows, in seconds."""
    n = len(values)
    distances = np.full((n, n), 2 * maximum_lag, dtype=float)
    overlap = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i, n):
            valid = np.isfinite(values[i]) & np.isfinite(values[j])
            overlap[i, j] = overlap[j, i] = valid.sum()
            if valid.sum() >= minimum_shared:
                distances[i, j] = distances[j, i] = np.sqrt(np.mean((values[i, valid] - values[j, valid]) ** 2))
    np.fill_diagonal(distances, 0)
    return distances, overlap


def finite_median(values, axis=0):
    valid = np.isfinite(values).any(axis=axis)
    result = np.full(np.delete(values.shape, axis), np.nan)
    if axis != 0:
        raise ValueError('Median is defined across units')
    result[valid] = np.nanmedian(values[:, valid], axis=0)
    return result


def representative_clusters(distance, count, rng, restarts):
    """K-medoids with repeated distance-weighted initialization; no vector imputation."""
    n = len(distance)
    best_cost, best_labels = np.inf, None
    for restart in range(restarts):
        medoids = [int(np.argmin(distance.sum(1))) if restart == 0 else int(rng.integers(n))]
        for _ in range(count - 1):
            weights = distance[:, medoids].min(1) ** 2
            weights[medoids] = 0
            if weights.sum() == 0:
                remaining = np.setdiff1d(np.arange(n), medoids)
                medoids.append(int(rng.choice(remaining)))
            else:
                medoids.append(int(rng.choice(n, p=weights / weights.sum())))
        medoids = np.asarray(medoids)
        for _ in range(100):
            labels = distance[:, medoids].argmin(1)
            updated = medoids.copy()
            for group in range(count):
                ids = np.flatnonzero(labels == group)
                if len(ids):
                    updated[group] = ids[np.argmin(distance[np.ix_(ids, ids)].sum(1))]
            if np.array_equal(medoids, updated):
                break
            medoids = updated
        labels = distance[:, medoids].argmin(1)
        cost = distance[np.arange(n), medoids[labels]].sum()
        if cost < best_cost:
            best_cost, best_labels = cost, labels + 1
    return best_labels


def pattern_name(first, last):
    def phase(value):
        return 'lead' if value < -.15 else 'follow' if value > .15 else 'near zero'
    start, end = phase(first), phase(last)
    if abs(last - first) < .2:
        return f'{start}, similar early/late'
    if start == end:
        return f'{start}, shifts {"later" if last > first else "earlier"}'
    return f'{start} → {end}'


def timing_changes(cfg, units, lag, signed_r, starts, stops):
    """Describe within-unit early/late changes; select strong single-unit examples."""
    centers = (starts + stops) / 120
    rows = []
    for c, condition in enumerate(CONDITIONS):
        # Right choices are absent early; use the first period with reasonable coverage.
        early_stop = 30 if condition.startswith('left') else 40
        for u, unit in units.iterrows():
            early = (centers <= early_stop) & np.isfinite(lag[c, u])
            late = (centers >= 45) & np.isfinite(lag[c, u])
            if early.sum() < cfg.example_minimum_windows or late.sum() < cfg.example_minimum_windows:
                continue
            first, last = np.median(lag[c, u, early]), np.median(lag[c, u, late])
            early_r, late_r = np.median(signed_r[c, u, early]), np.median(signed_r[c, u, late])
            rows.append(dict(condition=condition, unit_index=u, unit_id=int(unit.id), region=unit.ccf_acronym,
                             sorting=unit.decoder_label, early_stop_min=early_stop, late_start_min=45,
                             early_windows=int(early.sum()), late_windows=int(late.sum()),
                             early_lag_s=first, late_lag_s=last, change_s=last - first,
                             early_r=early_r, late_r=late_r,
                             strong_positive=bool(min(early_r, late_r) >= cfg.example_minimum_r)))
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=['unit_id', 'unit_index', 'selected_example', 'example_rank'])
    candidates = table.loc[table.strong_positive & table.sorting.eq('sua')].copy()
    candidates['absolute_change'] = candidates.change_s.abs()
    chosen = candidates.sort_values('absolute_change', ascending=False).drop_duplicates('unit_id').head(cfg.example_units)
    table['selected_example'] = table.unit_id.isin(chosen.unit_id)
    table['example_rank'] = table.unit_id.map({unit: i for i, unit in enumerate(chosen.unit_id)})
    return table


def analyze(cfg, units, lag, signed_r, starts, stops):
    memberships, summaries, selections, neighbors = [], [], [], []
    saved = {}
    reference_indices = np.flatnonzero(units.id.eq(cfg.reference_unit))
    if cfg.reference_unit is not None and len(reference_indices) != 1:
        raise ValueError('Reference unit missing or ambiguous')
    reference = int(reference_indices[0]) if len(reference_indices) else None
    rng = np.random.default_rng(cfg.seed)
    for c, condition in enumerate(CONDITIONS):
        eligible = np.flatnonzero(np.isfinite(lag[c]).sum(1) >= cfg.minimum_windows)
        distance, overlap = lag_distances(lag[c, eligible], cfg.minimum_shared_windows, cfg.maximum_lag_s)
        saved[condition + '_unit_index'] = eligible
        saved[condition + '_distance'] = distance
        saved[condition + '_overlap'] = overlap
        labels = np.ones(len(eligible), int)
        order = np.arange(len(eligible))
        score_best = -np.inf
        if len(eligible) >= 2:
            hierarchy = linkage(squareform(distance, checks=False), method='average', optimal_ordering=True)
            order = leaves_list(hierarchy)
            for k in range(2, min(cfg.maximum_clusters, len(eligible) - 1) + 1):
                candidate = representative_clusters(distance, k, rng, cfg.cluster_restarts)
                counts = np.bincount(candidate)
                keep = counts[candidate] >= cfg.minimum_cluster_size
                retained = np.unique(candidate[keep])
                coverage = keep.mean()
                score = np.nan
                if len(retained) >= 2 and coverage == 1:
                    score = silhouette_score(distance[np.ix_(keep, keep)], candidate[keep], metric='precomputed')
                    if score * coverage > score_best:
                        score_best = score * coverage
                        labels = np.where(keep, candidate, 0)
                selections.append(dict(condition=condition, requested_clusters=k,
                                       retained_clusters=len(retained), coverage=coverage, silhouette=score,
                                       coverage_weighted_score=score * coverage))
        # Stable cluster numbering follows early-to-late mean lag, not arbitrary linkage labels.
        group_ids = sorted(set(labels) - {0}, key=lambda group: np.nanmean(lag[c, eligible[labels == group]]))
        mapping = {group: i + 1 for i, group in enumerate(group_ids)}
        labels = np.array([mapping.get(group, 0) for group in labels])
        all_labels = np.full(len(units), -1, int)
        all_labels[eligible] = labels
        rank = {int(eligible[i]): r for r, i in enumerate(order)}
        for u in range(len(units)):
            count = int(np.isfinite(lag[c, u]).sum())
            memberships.append(dict(condition=condition, unit_index=u, unit_id=int(units.id.iloc[u]),
                                    cluster=int(all_labels[u]), eligible_windows=count, order=rank.get(u, -1),
                                    region=units.ccf_acronym.iloc[u], sorting=units.decoder_label.iloc[u],
                                    cell_label=units.label.iloc[u],
                                    status='too few windows' if all_labels[u] < 0 else 'small group' if all_labels[u] == 0 else 'clustered'))
        for group in sorted(set(labels) - {0}):
            group_local = np.flatnonzero(labels == group)
            group_units = eligible[group_local]
            trajectory = finite_median(lag[c, group_units])
            trajectory[np.isfinite(lag[c, group_units]).sum(0) < 3] = np.nan
            finite = trajectory[np.isfinite(trajectory)]
            first = float(np.median(finite[:3])) if len(finite) else np.nan
            last = float(np.median(finite[-3:])) if len(finite) else np.nan
            subdistance = distance[np.ix_(group_local, group_local)]
            medoid = group_units[np.argmin(subdistance.mean(1))]
            group_valid = np.isfinite(lag[c, group_units])
            positive_fraction = float(np.mean(signed_r[c, group_units][group_valid] > 0))
            observed_pairs = overlap[np.ix_(group_local, group_local)][np.triu_indices(len(group_local), 1)]
            centers = (starts + stops) / 120
            paired_changes = []
            for u in group_units:
                early = lag[c, u, centers <= 30]
                late = lag[c, u, centers >= 45]
                if np.isfinite(early).sum() >= 2 and np.isfinite(late).sum() >= 2:
                    paired_changes.append(float(np.nanmedian(late) - np.nanmedian(early)))
            summaries.append(dict(condition=condition, cluster=int(group), units=len(group_units),
                                  sua=int(units.decoder_label.iloc[group_units].eq('sua').sum()),
                                  mua=int(units.decoder_label.iloc[group_units].eq('mua').sum()),
                                  region_cp=int(units.ccf_acronym.iloc[group_units].eq('CP').sum()),
                                  region_acb=int(units.ccf_acronym.iloc[group_units].eq('ACB').sum()),
                                  early_lag_s=first, late_lag_s=last, change_s=last - first,
                                  pattern=pattern_name(first, last), representative_unit=int(units.id.iloc[medoid]),
                                  positive_correlation_fraction=positive_fraction,
                                  paired_units=len(paired_changes),
                                  median_paired_change_s=float(np.median(paired_changes)) if paired_changes else np.nan,
                                  paired_changes_at_least_300ms=int(np.sum(np.abs(paired_changes) >= .3)),
                                  comparable_pair_fraction=float(np.mean(observed_pairs >= cfg.minimum_shared_windows)) if len(observed_pairs) else np.nan))
        if reference is None:
            continue
        ref_valid = np.isfinite(lag[c, reference])
        for u in eligible:
            if u == reference:
                continue
            shared = ref_valid & np.isfinite(lag[c, u])
            if shared.sum() >= cfg.minimum_shared_windows:
                diff = lag[c, u, shared] - lag[c, reference, shared]
                neighbors.append(dict(condition=condition, unit_index=int(u), unit_id=int(units.id.iloc[u]),
                                      shared_windows=int(shared.sum()), rms_difference_s=float(np.sqrt(np.mean(diff ** 2))),
                                      centered_rms_s=float(np.std(diff)), cluster=int(all_labels[u]),
                                      sorting=units.decoder_label.iloc[u], region=units.ccf_acronym.iloc[u]))
        print(f'{condition}: {len(eligible)} eligible; {len(set(labels) - {0})} clusters; '
              f'{sum(labels == 0)} in small groups', flush=True)
    neighbors = pd.DataFrame(neighbors, columns=['condition', 'unit_index', 'unit_id', 'shared_windows',
                                               'rms_difference_s', 'centered_rms_s', 'cluster', 'sorting', 'region'])
    # Four-condition matches must have enough shared timing estimates in every condition.
    joint = []
    for u, part in neighbors.groupby('unit_index'):
        if part.condition.nunique() != 4:
            continue
        row = part.iloc[0]
        joint.append(dict(condition='all_four', unit_index=u, unit_id=int(row.unit_id),
                          shared_windows=int(part.shared_windows.sum()),
                          rms_difference_s=float(np.sqrt(np.mean(part.rms_difference_s ** 2))),
                          centered_rms_s=float(np.sqrt(np.mean(part.centered_rms_s ** 2))), cluster=-1,
                          sorting=row.sorting, region=row.region))
    neighbors = pd.concat([neighbors, pd.DataFrame(joint)], ignore_index=True)
    neighbors = neighbors.sort_values(['condition', 'rms_difference_s']).reset_index(drop=True)
    neighbors['rank'] = neighbors.groupby('condition').cumcount() + 1
    return pd.DataFrame(memberships), pd.DataFrame(summaries), pd.DataFrame(selections), neighbors, saved
