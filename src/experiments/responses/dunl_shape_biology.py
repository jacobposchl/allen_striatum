"""Biological annotation of frozen trial-shape assignments, with matched comparisons."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters


def behavioral_labels(trials):
    result = trials.copy()
    responded = result.animal_response.isin([0, 1])
    known = result.rewarded.isin([0, 1])
    timed = (result.outcome_time >= result.goCue_start_time) & (result.outcome_time < result.stop_time)
    timed &= result.outcome_time-result.goCue_start_time <= 5.
    valid = result.auto_waterL.eq(0) & result.auto_waterR.eq(0)
    if 'outcome_precedes_cue' in result:
        valid &= ~result.outcome_precedes_cue.astype(bool)
    result['condition'] = np.select([valid & responded & known & timed & result.rewarded.eq(1),
                                    valid & responded & known & timed & result.rewarded.eq(0),
                                    valid & result.animal_response.eq(2)],
                                   ['Reward', 'Omission', 'No response'], default='Excluded')
    result['choice'] = result.animal_response.map({0: 'Left', 1: 'Right', 2: 'None'})
    result['reaction_time_s'] = result.reward_outcome_time-result.goCue_start_time
    result['chosen_reward_probability'] = np.where(result.animal_response.eq(0),
                                                   result.reward_probabilityL, result.reward_probabilityR)
    return result


def hierarchical_mean(table, value, rng, repeats):
    """Equal-animal estimate; bootstrap animals, recordings, then neurons."""
    usable = table.loc[np.isfinite(table[value])]
    animals = usable.animal.unique()
    hierarchy = {a: [g[value].to_numpy() for _, g in usable[usable.animal == a].groupby('recording_file')]
                 for a in animals}
    animal_means = np.array([np.mean([v.mean() for v in hierarchy[a]]) for a in animals])
    draws = np.empty(repeats)
    for rep in range(repeats):
        means = []
        for a in rng.choice(animals, len(animals), replace=True):
            groups = hierarchy[a]
            means.append(np.mean([rng.choice(groups[i], len(groups[i]), replace=True).mean()
                                  for i in rng.integers(len(groups), size=len(groups))]))
        draws[rep] = np.mean(means)
    return float(animal_means.mean()), *np.quantile(draws, [.025, .975])


def unit_group_comparison(units, grouping, positive, negative, adjustment, cfg, rng):
    """Permute unit labels within recording and adjustment strata; balance animals."""
    records = []
    for key, group in units.groupby(['animal', 'recording_file', adjustment]):
        group = group[group[grouping].isin([positive, negative])]
        values = group.balanced_rise_fraction.to_numpy()
        indicator = group[grouping].eq(positive).to_numpy()
        n_pos, n_neg = indicator.sum(), (~indicator).sum()
        if min(n_pos, n_neg) == 0:
            continue
        observed = values[indicator].mean()-values[~indicator].mean()
        null = []
        for _ in range(cfg.permutations):
            perm = rng.permutation(indicator)
            null.append(values[perm].mean()-values[~perm].mean())
        records.append(dict(animal=key[0], recording_file=key[1], stratum=str(key[2]),
                            positive_units=n_pos, negative_units=n_neg, weight=n_pos*n_neg/(n_pos+n_neg),
                            effect=observed, null=np.asarray(null)))
    if not records:
        raise ValueError('No matched strata for the requested unit comparison')
    strata = pd.DataFrame(records)
    record_rows = []
    for (animal, recording), group in strata.groupby(['animal', 'recording_file']):
        record_rows.append(dict(animal=animal, recording_file=recording,
            effect=np.average(group.effect, weights=group.weight),
            null=np.average(np.stack(group['null']), axis=0, weights=group.weight)))
    recording_table = pd.DataFrame(record_rows)
    animal_rows = []
    for animal, group in recording_table.groupby('animal'):
        animal_rows.append(dict(animal=animal, effect=group.effect.mean(), null=np.stack(group['null']).mean(axis=0)))
    effects = pd.DataFrame(animal_rows)
    observed, null = effects.effect.mean(), np.stack(effects['null']).mean(axis=0)
    p = (1+np.sum(np.abs(null-null.mean()) >= abs(observed-null.mean())))/(1+len(null))
    summary = dict(comparison=f'{positive} minus {negative}', effect_pp=100*observed,
                   permutation_p=p, animals=len(effects), recordings=len(recording_table),
                   matching=f'recording + {adjustment}; outcome-balanced unit preferences',
                   positive_units=int(strata.positive_units.sum()), negative_units=int(strata.negative_units.sum()))
    return summary, effects.drop(columns='null').assign(comparison=summary['comparison']), strata.drop(columns='null')


def residualized_outcome(y, valid, rewards, strata):
    """Within-neuron linear probability slope, controlling trial strata.

    Columns of rewards are simultaneous trial-label permutations shared by all units.
    Missing/zero-spike shapes are omitted per neuron, without changing other neurons.
    """
    centered = np.zeros_like(y, dtype=float)
    denominator = valid@rewards
    for value in np.unique(strata):
        take = strata == value
        n = valid[:, take].sum(axis=1, keepdims=True)
        mean = y[:, take].sum(axis=1, keepdims=True)/np.maximum(n, 1)
        centered[:, take] = (y[:, take]-mean)*valid[:, take]
        r = valid[:, take]@rewards[take]
        denominator -= r*r/np.maximum(n, 1)
    return np.divide(centered@rewards, denominator, out=np.full(denominator.shape, np.nan), where=denominator > 1e-8)



def full_curve_statistics(curves, valid, rewards, strata):
    """RMS magnitude of the matched reward contrast over the complete response curve."""
    centered = np.zeros_like(curves, dtype=float)
    denominator = valid@rewards
    for value in np.unique(strata):
        take = strata == value
        n = valid[:, take].sum(axis=1, keepdims=True)
        mean = (curves[:, take]*valid[:, take, None]).sum(axis=1)/np.maximum(n, 1)
        centered[:, take] = (curves[:, take]-mean[:, None])*valid[:, take, None]
        r = valid[:, take]@rewards[take]
        denominator -= r*r/np.maximum(n, 1)
    result = np.full(denominator.shape, np.nan)
    flat = centered.transpose(0, 2, 1).reshape(-1, centered.shape[1])
    for start in range(0, rewards.shape[1], 100):
        end = min(start+100, rewards.shape[1])
        numerator = (flat@rewards[:, start:end]).reshape(len(curves), curves.shape[-1], -1)
        beta = np.divide(numerator, denominator[:, None, start:end], out=np.full_like(numerator, np.nan),
                         where=denominator[:, None, start:end] > 1e-8)
        result[:, start:end] = np.sqrt((beta**2).mean(axis=1))
    return result


def outcome_control(data, cfg, rng):
    unit_results, animal_effects, animal_curve_effects = [], {}, {}
    reconstructed = np.load(resolve(cfg.reconstructions))["rates"]
    for recording, group in data[data.condition.isin(['Reward', 'Omission'])].groupby('recording_file'):
        trials = group.drop_duplicates('source_trial_row').sort_values('source_trial_row')
        indices = np.sort(group.unit_index.unique())
        matrix = group.pivot(index='unit_index', columns='source_trial_row', values='shape').reindex(
            index=indices, columns=trials.source_trial_row).to_numpy()
        valid = np.isfinite(matrix) & (matrix > 0)
        y = (matrix == 2).astype(float)
        observed = trials.condition.eq('Reward').to_numpy(float)
        blocks = trials.source_trial_row.to_numpy()//cfg.trial_block_size
        strata = pd.factorize(pd.MultiIndex.from_arrays([blocks, trials.choice, trials.chosen_reward_probability]))[0]
        reward_matrix = np.tile(observed[:, None], (1, cfg.permutations+1))
        for value in np.unique(strata):
            rows = np.flatnonzero(strata == value)
            for rep in range(1, cfg.permutations+1):
                reward_matrix[rows, rep] = rng.permutation(observed[rows])
        slopes = residualized_outcome(y, valid.astype(float), reward_matrix, strata)
        eligible = ((valid@observed >= cfg.minimum_trials_per_outcome) &
                    (valid@(1-observed) >= cfg.minimum_trials_per_outcome) & np.isfinite(slopes[:, 0]))
        # A few sparse units have no estimable contrast under some allowed assignments.
        # Use the same estimable unit set for the observed statistic and every shuffle.
        eligible &= np.isfinite(slopes).all(axis=1)
        if not eligible.any():
            continue
        cache_rows = group.pivot(index='unit_index', columns='source_trial_row', values='cache_row').reindex(
            index=indices, columns=trials.source_trial_row).to_numpy(dtype=int)
        curves = reconstructed[cache_rows]
        curves = curves-curves.mean(axis=2, keepdims=True)
        curves /= np.maximum(np.sqrt((curves**2).mean(axis=2, keepdims=True)), 1e-12)
        magnitude = full_curve_statistics(curves, valid.astype(float), reward_matrix, strata)
        per_unit_p = (1+(magnitude[:, 1:] >= magnitude[:, :1]).sum(axis=1))/(cfg.permutations+1)
        unit_results.extend(dict(unit_index=i, controlled_reward_effect=effect,
            outcome_shape_distance=mag, shape_distance_shuffle_mean=null_mean, shape_outcome_p=p)
            for i, effect, mag, null_mean, p in zip(indices[eligible], slopes[eligible, 0],
                magnitude[eligible, 0], magnitude[eligible, 1:].mean(axis=1), per_unit_p[eligible]))
        animal = group.animal.iloc[0]
        animal_effects.setdefault(animal, []).append(slopes[eligible].mean(axis=0))
        animal_curve_effects.setdefault(animal, []).append(magnitude[eligible].mean(axis=0))
        print(f'{recording}: matched full-curve outcome test, {eligible.sum()} neurons.', flush=True)
    effects = np.stack([np.mean(rows, axis=0) for rows in animal_effects.values()])
    statistic = effects.mean(axis=0)
    p = (1+np.sum(np.abs(statistic[1:]) >= abs(statistic[0])))/(cfg.permutations+1)
    per_animal = pd.DataFrame(dict(animal=list(animal_effects), effect=effects[:, 0],
                                   comparison='Reward minus omission, matched'))
    curve_effects = np.stack([np.mean(rows, axis=0) for rows in animal_curve_effects.values()])
    curve_statistic = curve_effects.mean(axis=0)
    curve_p = (1+np.sum(curve_statistic[1:] >= curve_statistic[0]))/(cfg.permutations+1)
    curve_summary = dict(comparison='Reward vs omission, complete shape', effect_pp=np.nan,
        permutation_p=curve_p, animals=len(curve_effects), recordings=sum(map(len, animal_curve_effects.values())),
        matching='same neuron + choice + reward probability + local trial block; full normalized response curve',
        positive_units=len(unit_results), negative_units=len(unit_results), shape_distance=curve_statistic[0],
        shape_distance_shuffle_mean=curve_statistic[1:].mean())
    per_animal['shape_distance'] = curve_effects[:, 0]
    per_animal['shape_distance_shuffle_mean'] = curve_effects[:, 1:].mean(axis=1)
    return (pd.DataFrame(unit_results), per_animal, curve_summary,
            dict(comparison='Reward minus omission, matched', effect_pp=100*statistic[0],
                 permutation_p=p, animals=len(effects), recordings=sum(map(len, animal_effects.values())),
                 matching='same neuron + choice + chosen reward probability + 20-trial block; shared trial permutations',
                 positive_units=len(unit_results), negative_units=len(unit_results)))


def run(cfg):
    require_compute()
    rng = np.random.default_rng(cfg.seed)
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    source_cfg = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(source_cfg.unit_filters) != load_unit_filters():
        raise ValueError('Shape analysis uses different unit filters')
    units = pd.read_csv(source/'neuron_repertoires.csv')
    assignments = pd.read_csv(source/'trial_shapes.csv')
    assignments['cache_row'] = np.arange(len(assignments))
    assignments = assignments[assignments.split == 'test']
    if assignments['shape'].max() != 2:
        raise ValueError('This analysis expects the frozen two-family solution')
    trial_tables = []
    for recording, selected in units.groupby('recording_file'):
        with Recording(resolve(cfg.recording_root)/(recording+'.h5')) as rec:
            _, current = selected_units(rec, unit_filters=cfg.unit_filters)
            if set(current.global_unit_id) != set(selected.global_unit_id):
                raise ValueError('Unit identities no longer match the frozen analysis')
            trials = behavioral_labels(read_trials(rec, 0.))
        trials['recording_file'] = recording
        fields = ['recording_file', 'source_trial_row', 'condition', 'choice', 'reaction_time_s',
                  'chosen_reward_probability', 'goCue_start_time']
        trial_tables.append(trials[fields])
    behavior = pd.concat(trial_tables, ignore_index=True)
    data = assignments.merge(units[['unit_index','animal','recording_file','label','ccf_acronym']],
                             on='unit_index', validate='many_to_one')
    data = data.merge(behavior, on=['recording_file','source_trial_row'], validate='many_to_one', suffixes=('', '_source'))
    np.testing.assert_allclose(data.goCue_start_time, data.goCue_start_time_source)
    behavior = data.drop_duplicates(['recording_file','source_trial_row'])[list(behavior.columns)]
    behavior.to_csv(output/'behavior_trials.csv', index=False)
    data['rise'] = np.where(data['shape'] > 0, data['shape'].eq(2).astype(float), np.nan)
    condition_rows = data.groupby(['unit_index','condition']).agg(
        trials=('shape','size'), assigned_trials=('rise','count'), rise_fraction=('rise','mean'),
        mean_rate_hz=('spike_count', lambda v: v.mean()/5.5)).reset_index()
    condition_rows.to_csv(output/'unit_condition_shapes.csv', index=False)
    paired = condition_rows[condition_rows.condition.isin(['Reward','Omission'])].pivot(
        index='unit_index', columns='condition', values=['rise_fraction','assigned_trials'])
    keep = (paired['assigned_trials'] >= cfg.minimum_trials_per_outcome).all(axis=1)
    paired = paired[keep]
    table = units.merge(pd.DataFrame(dict(unit_index=paired.index,
        reward_rise_fraction=paired['rise_fraction']['Reward'].to_numpy(),
        omission_rise_fraction=paired['rise_fraction']['Omission'].to_numpy())), on='unit_index', validate='one_to_one')
    table['balanced_rise_fraction'] = (table.reward_rise_fraction+table.omission_rise_fraction)/2
    table['reward_effect'] = table.reward_rise_fraction-table.omission_rise_fraction
    print(f'{len(table)}/{len(units)} neurons have at least {cfg.minimum_trials_per_outcome} assigned trials per outcome.', flush=True)
    comparisons, animal_rows = [], []
    for name, positive, negative, adjustment in [('label','D2','D1','ccf_acronym'), ('ccf_acronym','CP','ACB','label')]:
        result, animals, strata = unit_group_comparison(table, name, positive, negative, adjustment, cfg, rng)
        comparisons.append(result)
        animal_rows.append(animals)
        strata.to_csv(output/f'{name}_matched_strata.csv', index=False)
    print('Checking reward association within neuron, choice, reward probability, and local trial block.', flush=True)
    controlled, animals, curve_result, result = outcome_control(data, cfg, rng)
    from scipy.stats import false_discovery_control
    controlled["shape_outcome_q"] = false_discovery_control(controlled.shape_outcome_p.to_numpy())
    comparisons.append(curve_result)
    comparisons.append(result)
    animal_rows.append(animals)
    table = table.merge(controlled, on='unit_index', how='left', validate='one_to_one')
    table.to_csv(output/'neuron_biology.csv', index=False)
    summary = []
    for field, groups in [('label',['D1','D2','Unlabeled']), ('ccf_acronym',['CP','ACB'])]:
        for group in groups:
            subset = table[table[field] == group]
            for variable in ['balanced_rise_fraction','reward_rise_fraction','omission_rise_fraction','reward_effect','controlled_reward_effect']:
                mean, low, high = hierarchical_mean(subset, variable, rng, cfg.bootstrap_repeats)
                summary.append(dict(grouping=field, group=group, variable=variable, units=len(subset),
                                    mean=mean, ci_low=low, ci_high=high))
    for variable in ['reward_rise_fraction','omission_rise_fraction','reward_effect','controlled_reward_effect']:
        mean, low, high = hierarchical_mean(table, variable, rng, cfg.bootstrap_repeats)
        summary.append(dict(grouping='all', group='All', variable=variable, units=len(table), mean=mean, ci_low=low, ci_high=high))
    summary = pd.DataFrame(summary)
    summary.to_csv(output/'group_summary.csv', index=False)
    tests = pd.DataFrame(comparisons)
    from scipy.stats import false_discovery_control
    tests['fdr_q'] = false_discovery_control(tests.permutation_p.to_numpy())
    tests.to_csv(output/'matched_comparisons.csv', index=False)
    pd.concat(animal_rows).to_csv(output/'animal_effects.csv', index=False)
    cfg.resolved = dict(units=len(units), paired_outcome_units=len(table),
        controlled_outcome_units=len(controlled),
        controlled_eligibility='At least five assigned trials per outcome and an estimable contrast for observed and all permuted labels',
        split='Frozen held-out test trials only; shape labels unchanged',
        outcome_definition='Reward or omission only for a left/right response with known reward status, no automatic water, valid outcome timing within 5 s of cue; no-response is separate',
        group_preference='Equal reward/omission weighting within neuron; matched recording/anatomy or recording/cell-type contrasts',
        population_weighting='Equal animals; equal recordings within animal; equal neurons within recording',
        confidence_intervals='Hierarchical bootstrap: animal, recording, neuron; 4 observed animals',
        full_shape_responsive_units=int((controlled.shape_outcome_q < .05).sum()),
        inference='Four global stratified permutation tests with Benjamini-Hochberg correction; separate FDR family across per-neuron full-curve tests; associations in this cohort, not causal effects')
    OmegaConf.save(cfg, output/'config.yaml')
    print(tests.to_string(index=False), flush=True)
    print(summary[summary.grouping.eq('all')].to_string(index=False), flush=True)
    from src.experiments.responses.dunl_shape_biology_plot import draw
    draw(cfg, data, table, summary, resolve(cfg.reconstructions), output)
