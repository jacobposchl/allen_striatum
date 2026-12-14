"""Laterality of frozen DUNL shapes, with shared within-recording choice permutations."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.dunl_shape_states import normalize_shapes
from src.experiments.responses.dunl_shape_biology import residualized_outcome


def hemisphere_labels(ml, midline):
    ml = np.asarray(ml, dtype=float)
    if not np.isfinite(ml).all() or np.any(ml == midline):
        raise ValueError('Hemisphere requires finite off-midline CCF coordinates')
    return np.where(ml < midline, 'Left', 'Right')


def matched_curve_terms(curves, valid, assignments, strata):
    """Within-unit/stratum demeaned curves and binary-regressor sum of squares."""
    centered = np.zeros_like(curves, dtype=float)
    denominator = valid @ assignments
    for value in np.unique(strata):
        take = strata == value
        n = np.maximum(valid[:, take].sum(axis=1, keepdims=True), 1)
        mean = (curves[:, take] * valid[:, take, None]).sum(axis=1) / n
        centered[:, take] = (curves[:, take] - mean[:, None]) * valid[:, take, None]
        r = valid[:, take] @ assignments[take]
        denominator -= r * r / n
    return centered, denominator


def group_masks(units):
    yield 'All', np.ones(len(units), dtype=bool)
    for field in ['hemisphere', 'label', 'ccf_acronym']:
        for value in sorted(units[field].unique()):
            yield str(value), units[field].eq(value).to_numpy()


def choice_analysis(meta, shapes, units, cfg):
    rng = np.random.default_rng(cfg.seed)
    per_unit, curve_rows, group_records = [], [], []
    for recording, data in meta[meta.condition.isin(['Reward', 'Omission'])].groupby('recording_file'):
        trials = data.drop_duplicates('source_trial_row').sort_values('source_trial_row')
        ids = np.sort(data.unit_index.unique())
        rows = data.pivot(index='unit_index', columns='source_trial_row', values='test_row').reindex(
            index=ids, columns=trials.source_trial_row).to_numpy(dtype=int)
        labels = meta['shape'].to_numpy()[rows]
        valid = (labels > 0).astype(float)
        right = trials.choice.eq('Right').to_numpy(float)
        strata = pd.factorize(pd.MultiIndex.from_arrays([
            trials.source_trial_row // cfg.trial_block_size, trials.condition]))[0]
        assignments = np.tile(right[:, None], (1, cfg.permutations + 1))
        for value in np.unique(strata):
            take = np.flatnonzero(strata == value)
            for rep in range(1, cfg.permutations + 1):
                assignments[take, rep] = rng.permutation(right[take])
        curves = shapes[rows] * np.sqrt(shapes.shape[-1])
        centered, denominator = matched_curve_terms(curves, valid, assignments, strata)
        eligible = ((valid @ right >= cfg.minimum_trials_per_choice) &
                    (valid @ (1-right) >= cfg.minimum_trials_per_choice) &
                    (denominator > 1e-8).all(axis=1))
        if not eligible.any():
            print(f'{recording}: no estimable two-choice comparison.', flush=True)
            continue
        selected = units.set_index('unit_index').loc[ids[eligible]].reset_index()
        sign = np.where(selected.hemisphere.eq('Left'), 1., -1.)
        family = residualized_outcome((labels == 2).astype(float), valid, assignments, strata)[eligible] * sign[:, None]
        centered, denominator = centered[eligible], denominator[eligible]
        flat = centered.transpose(0, 2, 1).reshape(-1, centered.shape[1])
        magnitudes = np.empty_like(denominator)
        groups = {}
        for name, mask in group_masks(selected):
            groups[name] = dict(mask=mask, signed=np.empty((shapes.shape[-1], cfg.permutations+1)))
        observed = None
        for start in range(0, cfg.permutations + 1, 100):
            end = min(start + 100, cfg.permutations + 1)
            beta = (flat @ assignments[:, start:end]).reshape(len(selected), shapes.shape[-1], -1)
            beta /= denominator[:, None, start:end]
            beta *= sign[:, None, None]
            magnitudes[:, start:end] = np.sqrt((beta**2).mean(axis=1))
            if start == 0:
                observed = beta[:, :, 0].copy()
            for value in groups.values():
                value['signed'][:, start:end] = beta[value['mask']].mean(axis=0)
        p = (1 + (magnitudes[:, 1:] >= magnitudes[:, :1]).sum(axis=1)) / (cfg.permutations+1)
        family_p = (1 + (np.abs(family[:, 1:]) >= np.abs(family[:, :1])).sum(axis=1)) / (cfg.permutations+1)
        for j, unit in selected.iterrows():
            n_right = int(valid[eligible][j] @ right)
            n_left = int(valid[eligible][j] @ (1-right))
            per_unit.append(dict(unit_index=unit.unit_index,
                ipsi_trials=n_left if sign[j] > 0 else n_right,
                contra_trials=n_right if sign[j] > 0 else n_left,
                contra_minus_ipsi_rise=family[j, 0], family_choice_p=family_p[j],
                laterality_shape_distance=magnitudes[j, 0], laterality_p=p[j]))
            for time_index, value in enumerate(observed[j]):
                curve_rows.append(dict(unit_index=unit.unit_index, time_index=time_index, contra_minus_ipsi=value))
        for name, values in groups.items():
            mask = values['mask']
            group_records.append(dict(group=name, animal=int(selected.animal.iloc[0]),
                recording_file=recording, units=int(mask.sum()),
                family=family[mask].mean(axis=0), magnitude=magnitudes[mask].mean(axis=0),
                signed=values['signed']))
        print(f'{recording}: {len(selected)} neurons with both choices.', flush=True)
    table = pd.DataFrame(per_unit)
    table['laterality_q'] = false_discovery_control(table.laterality_p.to_numpy())
    table['family_choice_q'] = false_discovery_control(table.family_choice_p.to_numpy())
    summary, animal_rows, population_curves = [], [], []
    records = pd.DataFrame(group_records)
    for name, group in records.groupby('group'):
        animals = []
        for animal, sessions in group.groupby('animal'):
            values = {field: np.stack(sessions[field]).mean(axis=0) for field in ['family', 'magnitude', 'signed']}
            animals.append(values)
            animal_rows.append(dict(group=name, animal=animal, recordings=len(sessions), units=sessions.units.sum(),
                contra_minus_ipsi_rise=values['family'][0], mean_curve_distance=values['magnitude'][0]))
        values = {field: np.stack([a[field] for a in animals]).mean(axis=0) for field in ['family', 'magnitude', 'signed']}
        tests = {'early_rise_preference': np.abs(values['family']),
                 'any_shape_difference': values['magnitude'],
                 'common_direction_curve': np.sqrt((values['signed']**2).mean(axis=0))}
        for test, statistic in tests.items():
            summary.append(dict(group=name, test=test, units=int(group.units.sum()), animals=len(animals),
                recordings=len(group), effect=values['family'][0] if test=='early_rise_preference' else statistic[0],
                null_mean=statistic[1:].mean(), permutation_p=(1+np.sum(statistic[1:]>=statistic[0]))/(cfg.permutations+1)))
        for index, value in enumerate(values['signed'][:, 0]):
            population_curves.append(dict(group=name, time_index=index, contra_minus_ipsi=value))
    summary = pd.DataFrame(summary)
    summary['q'] = false_discovery_control(summary.permutation_p.to_numpy())
    return table, pd.DataFrame(curve_rows), summary, pd.DataFrame(animal_rows), pd.DataFrame(population_curves)


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    source_cfg = OmegaConf.load(resolve(cfg.source)/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    for path in [resolve(cfg.source), resolve(cfg.flexibility), resolve(cfg.biology)]:
        if OmegaConf.to_container(OmegaConf.load(path/'config.yaml').unit_filters) != OmegaConf.to_container(cfg.unit_filters):
            raise ValueError(f'Incompatible cached unit selection: {path}')
    coordinates = pd.read_csv(resolve(cfg.units))
    if not unit_filter_mask(coordinates, cfg.unit_filters).all():
        raise ValueError('Cached units do not satisfy shared unit filters')
    units = pd.read_csv(resolve(cfg.flexibility)/'ranked_neurons.csv')
    units = units.merge(coordinates[['unit_index', 'global_unit_id', 'ccf_ml']],
        on=['unit_index', 'global_unit_id'], validate='one_to_one', how='left')
    units['hemisphere'] = hemisphere_labels(units.ccf_ml, cfg.ccf_ml_midline_um)
    units['top_quartile'] = units.variability_rank.le(units.variability_rank.notna().sum()//4)
    coverage = units.groupby(['animal','recording_file','hemisphere','label','ccf_acronym']).size().rename('units').reset_index()
    coverage.to_csv(output/'hemisphere_coverage.csv', index=False)
    sessions = units.groupby(['animal','recording_file','hemisphere']).agg(
        units=('unit_index','size'), mean_excess_variability=('excess_shape_variability','mean'),
        mean_rise_preference=('balanced_rise_fraction','mean'), top_quartile_units=('top_quartile','sum')).reset_index()
    sessions.to_csv(output/'hemisphere_session_metrics.csv', index=False)
    # Every session is unilateral: neither neuron-label permutations nor neuron-level t tests
    # separate hemisphere from recording. Preserve the descriptive cross-session comparison.
    bilateral_sessions = (sessions.groupby('recording_file').hemisphere.nunique() > 1).sum()
    cfg.resolved = dict(bilateral_recordings=int(bilateral_sessions), hemisphere_comparison='Descriptive: hemisphere is confounded with recording; no neuron-level hemisphere p value',
        choice_mapping='Left hemisphere: left choice ipsilateral; right hemisphere: right choice ipsilateral',
        choice_test='Shared choice permutations within recording, outcome and 20-source-trial block; at least 5 assigned trials per choice; all permutations estimable',
        population='Equal animals, equal recordings within animal, equal eligible neurons within recording',
        correction='BH across 711 neuron full-curve tests; separate BH across family tests; BH across all population groups and test types',
        scope='Frozen test trials, -0.5 to +5 s, 50 ms bins; per-trial temporal mean and amplitude removed',
        source_fingerprint=source_cfg.resolved.source_fingerprint)
    saved = np.load(resolve(cfg.reconstructions))
    if str(saved['fingerprint']) != source_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction fingerprint mismatch')
    meta = pd.read_csv(resolve(cfg.source)/'trial_shapes.csv')
    take = np.flatnonzero(meta.split.eq('test'))
    shapes, _ = normalize_shapes(saved['rates'][take])
    times = saved['times']
    meta = meta.iloc[take].reset_index(drop=True)
    meta['test_row'] = np.arange(len(meta))
    meta = meta.merge(units[['unit_index','recording_file','hemisphere']], on='unit_index', validate='many_to_one')
    behavior = pd.read_csv(resolve(cfg.biology)/'behavior_trials.csv').drop(columns='goCue_start_time')
    meta = meta.merge(behavior, on=['recording_file','source_trial_row'], validate='many_to_one').sort_values('test_row').reset_index(drop=True)
    if not np.array_equal(meta.test_row, np.arange(len(shapes))):
        raise ValueError('Trial/reconstruction row mismatch')
    table, curves, summary, animals, population = choice_analysis(meta, shapes, units, cfg)
    units = units.merge(table, on='unit_index', how='left', validate='one_to_one')
    # Relabeling left/right to ipsi/contra changes only contrast sign, not per-neuron significance.
    if not np.allclose(units.choice_q, units.laterality_q, equal_nan=True):
        raise ValueError('Laterality magnitude tests disagree with existing left/right tests')
    units.to_csv(output/'neuron_laterality.csv', index=False)
    curves['time_s'] = times[curves.time_index]
    curves.to_csv(output/'unit_contra_minus_ipsi_curves.csv', index=False)
    population['time_s'] = times[population.time_index]
    population.to_csv(output/'population_contra_minus_ipsi_curves.csv', index=False)
    summary.to_csv(output/'population_tests.csv', index=False)
    animals.to_csv(output/'animal_laterality_effects.csv', index=False)
    cfg.resolved.correction = cfg.resolved.correction.replace('711', str(len(table)))
    OmegaConf.save(cfg, output/'config.yaml')
    print(summary.to_string(index=False), flush=True)
    print(units.groupby('hemisphere').agg(units=('unit_index','size'), tested=('laterality_q','count'),
        significant=('laterality_q', lambda v:(v<.05).sum()), family_significant=('family_choice_q',lambda v:(v<.05).sum())).to_string(), flush=True)
    from src.experiments.responses.dunl_shape_laterality_plot import draw
    draw(units, sessions, curves, population, animals, summary, output)
    from src.experiments.responses.dunl_shape_laterality_plot import draw_examples
    draw_examples(meta, shapes, times, units, cfg, output)
