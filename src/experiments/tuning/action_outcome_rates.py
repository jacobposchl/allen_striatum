"""Exploratory rate comparison conditional on session and sorting category."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def stratified_test(data, name):
    # The weighted within-stratum difference equals a fixed-stratum OLS slope.
    # Only strata containing both exclusive groups contribute information.
    null = np.zeros(1)
    numerator, total_weight = 0., 0.
    used = []
    for _, part in data.groupby(['session', 'sorting']):
        outcome = part.post_outcome.to_numpy(bool)
        n1, n0 = int(outcome.sum()), int((~outcome).sum())
        if not n1 or not n0:
            continue
        y = np.log(part.rate_hz.to_numpy())
        weight = n1 * n0 / len(part)
        numerator += weight * (y[outcome].mean() - y[~outcome].mean())
        total_weight += weight
        choices = list(combinations(range(len(part)), n1))
        values = np.array([weight * (y[list(indices)].sum() / n1 -
                           (y.sum() - y[list(indices)].sum()) / n0) for indices in choices])
        if len(null) * len(values) > 2_000_000:
            raise ValueError('Too many exact permutations for this small-sample comparison')
        null = (null[:, None] + values[None, :]).ravel()
        used.append(part)
    if not used:
        raise ValueError('No strata contain both groups')
    used = pd.concat(used)
    observed = numerator / total_weight
    probability = np.mean(np.abs(null / total_weight) >= abs(observed) - 1e-12)
    result = dict(comparison=name, action_units=int(used.pre_action.sum()),
                  outcome_units=int(used.post_outcome.sum()), sessions=used.session.nunique(),
                  strata=len(used.groupby(['session', 'sorting'])), permutations=len(null),
                  action_median_hz=used.loc[used.pre_action, 'rate_hz'].median(),
                  outcome_median_hz=used.loc[used.post_outcome, 'rate_hz'].median(),
                  log_rate_difference=observed, adjusted_geometric_rate_ratio=np.exp(observed),
                  p_two_sided=probability)
    return result, used.assign(comparison=name)


def run(output):
    rates = pd.read_csv(output / 'unit_firing_rates.csv')
    exclusive = rates.loc[rates.pre_action ^ rates.post_outcome].copy()
    cp = exclusive.loc[exclusive.region.eq('CP')]
    results, inventories = [], []
    for name, data in [('CP: session and sorting matched', cp),
                       ('Unlabeled CP: session and sorting matched', cp.loc[cp.label.eq('Unlabeled')])]:
        counts = data.groupby(['session', 'sorting'])[['pre_action', 'post_outcome']].sum()
        if not counts.gt(0).all(axis=1).any():
            results.append(dict(comparison=name, status='No strata contain both groups',
                                action_units=0, outcome_units=0, sessions=0, strata=0,
                                permutations=0, p_two_sided=np.nan))
            continue
        result, units = stratified_test(data, name)
        result['status'] = 'tested'
        results.append(result)
        inventories.append(units)
    pd.DataFrame(results).to_csv(output / 'action_outcome_rate_comparison.csv', index=False)
    pd.concat(inventories if inventories else [exclusive.iloc[:0]]).to_csv(
        output / 'action_outcome_rate_comparison_units.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False))
    for label, data in [('All regions, unadjusted', exclusive), ('CP, unadjusted', cp)]:
        action = data.loc[data.pre_action, 'rate_hz']
        outcome = data.loc[data.post_outcome, 'rate_hz']
        print(label, 'n=', len(action), len(outcome), 'medians=', action.median(), outcome.median(),
              'Mann-Whitney p=', mannwhitneyu(action, outcome, alternative='two-sided').pvalue)
