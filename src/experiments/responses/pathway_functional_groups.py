"""Functional phenotypes and continuous effects in co-recorded D1/D2 neurons."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def functional_table(cfg):
    units = pd.read_csv(resolve(cfg.cohort)).sort_values('unit_index').reset_index(drop=True)
    filters = load_unit_filters()
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Cached units do not pass current shared filters')
    for name in ['flexibility', 'biology', 'states', 'direction_behavior', 'updating']:
        saved = OmegaConf.load(resolve(cfg[name]) / 'config.yaml')
        if saved.unit_filters != filters:
            raise ValueError(f'Filter mismatch in {name}')
    for recording, group in units.groupby('recording_file'):
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            _, current = selected_units(rec, unit_filters=filters)
        if set(current.global_unit_id) != set(group.global_unit_id):
            raise ValueError(f'Unit eligibility changed in {recording}')
        current = current.set_index('global_unit_id').loc[group.global_unit_id]
        np.testing.assert_array_equal(current.label, group.label)
    functional = pd.read_csv(resolve(cfg.flexibility) / 'ranked_neurons.csv').set_index('unit_index')
    functional = functional.reindex(units.unit_index).reset_index()
    np.testing.assert_array_equal(functional.global_unit_id, units.global_unit_id)
    np.testing.assert_array_equal(functional.label, units.label)
    table = units[['unit_index', 'global_unit_id', 'animal', 'recording_file', 'label',
                   'ccf_acronym', 'decoder_label']].copy()
    table['mean_rate_hz'] = functional.mean_rate_hz
    table['test_trials'] = functional.test_trials
    table['early_rise_profile'] = functional.dominant_shape.eq(2).astype(float)
    table['high_variability'] = functional.variability_rank.le(213).where(functional.variability_rank.notna()).astype(float)
    for name, column in [('outcome_associated', 'shape_outcome_q'), ('choice_associated', 'choice_q'),
                         ('response_associated', 'response_q')]:
        table[name] = functional[column].lt(.05).where(functional[column].notna()).astype(float)
    vertical = pd.read_csv(resolve(cfg.directions) / 'vertical_units.csv')
    table['vertical_direction'] = table.unit_index.isin(vertical.unit_index).astype(float)
    behavior = pd.read_csv(resolve(cfg.direction_behavior) / 'behavior_associations.csv')
    behavior = behavior[behavior.group.eq('All')].pivot(index='unit_index', columns='signal', values='q')
    confirmed = (behavior.Reconstruction < .05) & (behavior.Spikes < .05)
    table['behavior_confirmed'] = table.unit_index.map(confirmed.astype(float))
    updating = pd.read_csv(resolve(cfg.updating) / 'unit_associations.csv')
    updating = updating[updating.association.eq('observed_next_switch')].set_index('unit_index')
    table['next_switch_associated'] = table.unit_index.map(updating.q.lt(.05).astype(float))
    table['rise_preference'] = functional.balanced_rise_fraction
    table['excess_variability'] = functional.excess_shape_variability
    for name, effect, null in [('outcome_strength', 'outcome_shape_distance', 'shape_distance_shuffle_mean'),
                               ('choice_strength', 'choice_shape_distance', 'choice_shuffle_distance'),
                               ('response_strength', 'response_shape_distance', 'response_shuffle_distance')]:
        table[name] = functional[effect] - functional[null]
    # Label-blind rate strata are a sensitivity check for detection-power differences.
    median = table.groupby(['recording_file', 'ccf_acronym']).mean_rate_hz.transform('median')
    table['rate_band'] = np.where(table.mean_rate_hz >= median, 'higher', 'lower')
    binary = dict(early_rise_profile='Early-rise dominant profile', high_variability='Most variable quarter',
        outcome_associated='Outcome-associated shape', choice_associated='Choice-associated shape',
        response_associated='Response / nonresponse shape', vertical_direction='Vertical UMAP direction',
        behavior_confirmed='Behavior-linked, raw confirmed', next_switch_associated='Next stay/switch association')
    continuous = dict(rise_preference='Early-rise trial fraction', excess_variability='Noise-adjusted shape variability',
        outcome_strength='Outcome shape effect above shuffle', choice_strength='Choice shape effect above shuffle',
        response_strength='Response shape effect above shuffle')
    return table, binary, continuous


def matched_strata(table, value, columns):
    selected = table[table.label.isin(['D1', 'D2']) & table[value].notna()].copy()
    groups = []
    for key, group in selected.groupby(columns, sort=True):
        if set(group.label) != {'D1', 'D2'}:
            continue
        n1, n2 = group.label.eq('D1').sum(), group.label.eq('D2').sum()
        groups.append(dict(animal=int(group.animal.iloc[0]), recording_file=group.recording_file.iloc[0],
                           key=str(key), group=group, raw_weight=n1 * n2 / (n1 + n2)))
    if not groups:
        return []
    records = pd.DataFrame([{k: v for k, v in g.items() if k != 'group'} for g in groups])
    recording_total = records.groupby('recording_file').raw_weight.transform('sum')
    recordings_per_animal = records.groupby('animal').recording_file.transform('nunique')
    weights = records.raw_weight / recording_total / recordings_per_animal / records.animal.nunique()
    for group, weight in zip(groups, weights):
        group['weight'] = float(weight)
    return groups


def wilson(successes, number):
    z = norm.ppf(.975)
    p = successes / number
    center = (p + z * z / (2 * number)) / (1 + z * z / number)
    width = z * np.sqrt(p * (1 - p) / number + z * z / (4 * number ** 2)) / (1 + z * z / number)
    return center - width, center + width


def compare(table, value, binary, columns, cfg, seed):
    groups = matched_strata(table, value, columns)
    if not groups:
        return None, [], []
    rng = np.random.default_rng(seed)
    observed, null = 0., np.zeros(cfg.permutations)
    lower_variance, upper_variance = 0., 0.
    boot = np.zeros(cfg.bootstrap_repeats)
    grid = np.unique(np.quantile(np.concatenate([g['group'][value] for g in groups]), np.linspace(0, 1, 51)))
    cdf1, cdf2 = np.zeros(len(grid)), np.zeros(len(grid))
    null_cdf = np.zeros((cfg.permutations, len(grid)))
    details = []
    for group in groups:
        data, weight = group['group'], group['weight']
        y = data[value].to_numpy(float)
        d2 = data.label.eq('D2').to_numpy()
        a, b = y[~d2], y[d2]
        effect = b.mean() - a.mean()
        observed += weight * effect
        order = np.argsort(rng.random((cfg.permutations, len(y))), axis=1)
        assignment = np.zeros((cfg.permutations, len(y)))
        np.put_along_axis(assignment, order[:, :len(b)], 1., axis=1)
        positive = assignment @ y
        null += weight * (positive / len(b) - (y.sum() - positive) / len(a))
        if binary:
            l1, u1 = wilson(a.sum(), len(a))
            l2, u2 = wilson(b.sum(), len(b))
            lower_variance += weight ** 2 * ((b.mean() - l2) ** 2 + (u1 - a.mean()) ** 2)
            upper_variance += weight ** 2 * ((u2 - b.mean()) ** 2 + (a.mean() - l1) ** 2)
        else:
            boot += weight * (rng.choice(b, (cfg.bootstrap_repeats, len(b))).mean(axis=1)
                              - rng.choice(a, (cfg.bootstrap_repeats, len(a))).mean(axis=1))
            indicators = (y[:, None] <= grid).astype(float)
            counts = assignment @ indicators
            null_cdf += weight * (counts / len(b) - (indicators.sum(axis=0) - counts) / len(a))
            cdf1 += weight * indicators[~d2].mean(axis=0)
            cdf2 += weight * indicators[d2].mean(axis=0)
        details.append(dict(feature=value, animal=group['animal'], recording_file=group['recording_file'],
            stratum=group['key'], d1_units=len(a), d2_units=len(b), weight=weight,
            d1_mean=a.mean(), d2_mean=b.mean(), d2_minus_d1=effect))
    p = (1 + np.sum(np.abs(null) >= abs(observed) - 1e-12)) / (cfg.permutations + 1)
    if binary:
        low, high = max(-1., observed - np.sqrt(lower_variance)), min(1., observed + np.sqrt(upper_variance))
    else:
        low, high = np.quantile(boot, [.025, .975])
    details = pd.DataFrame(details)
    result = dict(feature=value, kind='fraction' if binary else 'continuous', effect=observed, ci_low=low,
        ci_high=high, permutation_p=p, d1_units=details.d1_units.sum(), d2_units=details.d2_units.sum(),
        recordings=details.recording_file.nunique(), animals=details.animal.nunique(), strata=len(groups))
    cdf_rows = []
    if not binary:
        statistic = np.mean((cdf2 - cdf1) ** 2)
        null_statistic = np.mean(null_cdf ** 2, axis=1)
        result['distribution_p'] = (1 + (null_statistic >= statistic - 1e-12).sum()) / (cfg.permutations + 1)
        cdf_rows = [dict(feature=value, x=x, d1_cdf=a, d2_cdf=b) for x, a, b in zip(grid, cdf1, cdf2)]
    return result, details.to_dict('records'), cdf_rows


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    table, binary, continuous = functional_table(cfg)
    table.to_csv(output / 'unit_functional_features.csv', index=False)
    coverage = table.groupby(['animal', 'recording_file', 'ccf_acronym', 'label']).size().unstack(fill_value=0)
    coverage.to_csv(output / 'label_coverage.csv')
    counts = []
    for feature, label in binary.items():
        for cell_type in ['D1', 'D2', 'Unlabeled']:
            x = table.loc[table.label.eq(cell_type), feature].dropna()
            counts.append(dict(feature=feature, description=label, label=cell_type, positive=int(x.sum()),
                               eligible=len(x), fraction=x.mean()))
    pd.DataFrame(counts).to_csv(output / 'group_label_counts.csv', index=False)
    results, details, cdfs = [], [], []
    for matching, columns in [('recording_region', ['recording_file', 'ccf_acronym']),
            ('recording_region_sorting_rate', ['recording_file', 'ccf_acronym', 'decoder_label', 'rate_band'])]:
        for i, (feature, label) in enumerate({**binary, **continuous}.items()):
            result, strata, cdf = compare(table, feature, feature in binary, columns, cfg, cfg.seed + i)
            if result is None:
                continue
            results.append(dict(**result, description=label, matching=matching))
            details.extend(dict(**row, matching=matching) for row in strata)
            cdfs.extend(dict(**row, matching=matching) for row in cdf)
        print(f'{matching}: pathway comparisons completed.', flush=True)
    results = pd.DataFrame(results)
    # Include the sensitivity analyses in the same exploratory multiplicity family.
    tests, locations = [], []
    for index, row in results.iterrows():
        tests.append(row.permutation_p)
        locations.append((index, 'q'))
        if np.isfinite(row.get('distribution_p', np.nan)):
            tests.append(row.distribution_p)
            locations.append((index, 'distribution_q'))
    for (index, name), q in zip(locations, false_discovery_control(tests)):
        results.loc[index, name] = q
    results.to_csv(output / 'matched_pathway_comparisons.csv', index=False)
    pd.DataFrame(details).to_csv(output / 'matched_strata.csv', index=False)
    pd.DataFrame(cdfs).to_csv(output / 'matched_distributions.csv', index=False)
    cfg.unit_filters = load_unit_filters()
    cfg.resolved = dict(features='Existing label-blind classifications and effect sizes; no reclustering or relabeling',
        high_variability='Original top 213 of 855 rankable units by noise-adjusted variability',
        groups='Overlapping functional phenotypes, not distinct validated cell classes; vertical band is post hoc; next-switch associations lack held-out validation; confirmed behavior restricted to 65 previously selected neurons',
        matching='Compare D2 minus D1 only where both occur within recording and region; harmonic unit-count weights across strata within recording, equal recordings within animal, equal animals',
        sensitivity='Additionally match SUA/MUA and label-blind within-recording/region median rate band; narrower overlap may change the population estimated',
        inference='20,000 label permutations within each matched stratum; label counts fixed; 36 tests including mean effects, continuous CDF distances, and sensitivity checks form one BH family',
        intervals='Binary effects: approximate weighted Newcombe/Wilson score intervals; continuous effects: within-stratum, within-label unit bootstrap. Both conditional on observed recordings, not animal-population confidence intervals.',
        interpretation='No fixed expected D1:D2 ratio; untagged units are not a third pathway or the complement of D1/D2. Failure to reject is not equivalence; tagging and functional-detection sensitivity can differ.')
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.responses.pathway_functional_groups_plot import plot_results
    plot_results(table, pd.DataFrame(counts), results, pd.DataFrame(cdfs), binary, continuous, output)
    print(results[results.matching.eq('recording_region')][
        ['feature', 'effect', 'ci_low', 'ci_high', 'q', 'distribution_q', 'd1_units', 'd2_units', 'recordings', 'animals']].to_string(index=False))
