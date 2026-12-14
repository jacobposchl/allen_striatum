"""Independent-trial behavior associations for response axes selected in UMAP."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_biology import behavioral_labels


GROUPS = {
    'Task': ['no_response', 'reward', 'right_choice', 'chosen_probability'],
    'Response latency': ['log_reaction_time'],
    'Licking': ['log_licks_0_1', 'log_licks_1_3', 'log_licks_3_5', 'lick_centroid_s'],
}
FEATURES = sum(GROUPS.values(), [])


def orthogonal_basis(matrix):
    if matrix.shape[1] == 0:
        return np.empty((len(matrix), 0))
    vectors, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > max(matrix.shape) * np.finfo(float).eps * max(singular[0], 1)
    return vectors[:, keep]


def partial_test(y, predictors, nuisance, permutations):
    """Freedman–Lane residual permutations within local trial blocks."""
    reduced = orthogonal_basis(nuisance)
    residual_y = y - reduced @ (reduced.T @ y)
    residual_x = predictors - reduced @ (reduced.T @ predictors)
    added = orthogonal_basis(residual_x)
    if added.shape[1] == 0 or len(y) - reduced.shape[1] - added.shape[1] < 5:
        return np.nan, np.nan
    permuted = residual_y[permutations]
    permuted -= reduced @ (reduced.T @ permuted)
    total = (permuted**2).sum(axis=0)
    explained = (added.T @ permuted)**2
    fractions = explained.sum(axis=0) / np.maximum(total, 1e-12)
    p = (1 + (fractions[1:] >= fractions[0] - 1e-12).sum()) / len(fractions)
    return float(fractions[0]), float(p)


def cross_validated_scores(x, y, trial_rows, cfg, rng):
    """Predict unused five-trial blocks; fit scaling and ridge coefficients on training rows."""
    groups = trial_rows // 5
    unique = np.unique(groups)
    if len(unique) < 5:
        return {}
    time = (trial_rows - trial_rows.mean()) / max(trial_rows.std(), 1)
    nuisance = np.column_stack([np.ones(len(y)), time])
    options = {'Time only': [], 'All': list(range(x.shape[1]))}
    for group, names in GROUPS.items():
        columns = [FEATURES.index(name) for name in names]
        options[group] = columns
        options['Without ' + group] = [i for i in range(x.shape[1]) if i not in columns]
    errors = {name: [] for name in options}
    for _ in range(cfg.cv_repeats):
        shuffled = rng.permutation(unique)
        assignment = {value: i % 5 for i, value in enumerate(shuffled)}
        folds = np.array([assignment[value] for value in groups])
        for fold in range(5):
            test = folds == fold
            # Guard against neighboring trials at train/test boundaries.
            train = ~test & (np.abs(trial_rows[:, None] - trial_rows[test][None]).min(axis=1) > 1)
            if train.sum() < 15:
                continue
            for name, columns in options.items():
                features = x[:, columns]
                mean, scale = features[train].mean(axis=0), features[train].std(axis=0)
                standardized = (features - mean) / np.maximum(scale, 1e-8)
                design = np.column_stack([nuisance, standardized])
                penalty = np.diag([0., 0.] + [cfg.ridge_alpha] * len(columns))
                beta = np.linalg.lstsq(design[train].T @ design[train] + penalty,
                                       design[train].T @ y[train], rcond=None)[0]
                errors[name].extend((y[test] - design[test] @ beta)**2)
    mse = {name: np.mean(values) for name, values in errors.items() if values}
    if not mse:
        return {}
    return {name: float(1 - value / mse['Time only']) for name, value in mse.items()}


def behavior_table(cfg, units):
    tables = []
    for recording, group in units.groupby('recording_file'):
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            _, current = selected_units(rec, unit_filters=load_unit_filters())
            if not set(group.global_unit_id).issubset(set(current.global_unit_id)):
                raise ValueError('Selected units no longer meet shared filters')
            trials = behavioral_labels(read_trials(rec, 0.))
            licks = np.sort(np.concatenate([rec.events('left_lick'), rec.events('right_lick')]))
            trials['speed_available'] = rec.has_signal('speed', 'behavior')
        trials['recording_file'] = recording
        trials['next_cue_s'] = trials.goCue_start_time.shift(-1) - trials.goCue_start_time
        trials['no_response'] = trials.condition.eq('No response').astype(float)
        trials['reward'] = trials.condition.eq('Reward').astype(float)
        trials['right_choice'] = trials.choice.eq('Right').astype(float)
        trials['chosen_probability'] = np.where(trials.no_response, 0, trials.chosen_reward_probability)
        responded = trials.condition.isin(['Reward', 'Omission'])
        trials['log_reaction_time'] = np.where(responded, np.log(np.maximum(trials.reaction_time_s, .001)), 0)
        trials.loc[~responded, 'reaction_time_s'] = np.nan
        for start, end in [(0, 1), (1, 3), (3, 5)]:
            count = np.searchsorted(licks, trials.goCue_start_time + end) - np.searchsorted(licks, trials.goCue_start_time + start)
            trials[f'log_licks_{start}_{end}'] = np.log1p(count)
        centroids = []
        for cue in trials.goCue_start_time:
            selected = licks[np.searchsorted(licks, cue):np.searchsorted(licks, cue + 5)] - cue
            centroids.append(selected.mean() if len(selected) else 0.)
        trials['lick_centroid_s'] = centroids
        tables.append(trials[['recording_file', 'source_trial_row', 'goCue_start_time', 'condition',
                              'choice', 'reaction_time_s', 'next_cue_s', 'speed_available'] + FEATURES])
    return pd.concat(tables, ignore_index=True)


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    source_cfg = OmegaConf.load(resolve(cfg.embedding) / 'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters) != load_unit_filters():
        raise ValueError('Embedding uses different unit filters')
    units = pd.read_csv(resolve(cfg.directions) / 'vertical_units.csv')
    mapped = pd.read_csv(resolve(cfg.embedding) / 'trial_coordinates.csv')
    assignments = pd.read_csv(resolve(cfg.shapes) / 'trial_shapes.csv')
    assignments['cache_row'] = np.arange(len(assignments))
    assignments = assignments[(assignments.split == 'test') & (assignments['shape'] > 0)
                              & assignments.unit_index.isin(units.unit_index)]
    behavior = behavior_table(cfg, units)
    cached = np.load(resolve(cfg.cache))
    if str(cached['fingerprint']) != source_cfg.resolved.source_fingerprint:
        raise ValueError('Response cache does not match the embedding')
    rates, counts, times = cached['rates'], cached['counts'], cached['times']
    test_rows, cv_rows, trial_rows, direction_rows, audit = [], [], [], [], []
    # The same random ordering is used for simultaneous trials across units.
    random_keys = {recording: rng.random((int(group.source_trial_row.max()) + 1, cfg.permutations))
                   for recording, group in behavior.groupby('recording_file')}
    for unit in units.itertuples():
        training = mapped[mapped.unit_index.eq(unit.unit_index)]
        z = rates[training.cache_row.to_numpy()].astype(float)
        z -= z.mean(axis=1, keepdims=True)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        axis = np.array([unit.axis_x, unit.axis_y]) * (1 if unit.axis_y >= 0 else -1)
        coordinates = training[['umap_1', 'umap_2']].to_numpy()
        position = (coordinates - coordinates.mean(axis=0)) @ axis
        direction = (z - z.mean(axis=0)).T @ position
        direction /= np.linalg.norm(direction)
        for time, weight in zip(times, direction):
            direction_rows.append(dict(unit_index=unit.unit_index, time_s=time, weight=weight))
        available = assignments[assignments.unit_index.eq(unit.unit_index)]
        available = available[~available.cache_row.isin(training.cache_row)]
        data = available.merge(behavior[behavior.recording_file.eq(unit.recording_file)],
                               on='source_trial_row', validate='one_to_one', suffixes=('', '_behavior'))
        np.testing.assert_allclose(data.goCue_start_time, data.goCue_start_time_behavior)
        eligible = data.condition.isin(['Reward', 'Omission', 'No response'])
        eligible &= np.isfinite(data[FEATURES]).all(axis=1)
        eligible &= data.next_cue_s.ge(5) | data.next_cue_s.isna()
        data = data[eligible].sort_values('source_trial_row').copy()
        audit.append(dict(unit_index=unit.unit_index, unused_assigned_trials=len(available),
                          eligible_trials=len(data), speed_available=bool(data.speed_available.any())))
        for signal, source in [('shape_score', rates), ('spike_shape_score', counts)]:
            curves = source[data.cache_row.to_numpy()].astype(float)
            curves -= curves.mean(axis=1, keepdims=True)
            curves /= np.maximum(np.linalg.norm(curves, axis=1, keepdims=True), 1e-12)
            data[signal] = curves @ direction
        data['animal'], data['label'], data['ccf_acronym'] = unit.animal, unit.label, unit.ccf_acronym
        trial_rows.append(data.drop(columns=['goCue_start_time_behavior']))
        if len(data) < cfg.minimum_trials:
            continue
        ids = data.source_trial_row.to_numpy(int)
        blocks = ids // cfg.trial_block_size
        nuisance = np.eye(len(np.unique(blocks)))[pd.factorize(blocks)[0]]
        permutations = np.tile(np.arange(len(data))[:, None], (1, cfg.permutations + 1))
        for block in np.unique(blocks):
            rows = np.flatnonzero(blocks == block)
            keys = random_keys[unit.recording_file][ids[rows]]
            permutations[rows, 1:] = rows[np.argsort(keys, axis=0)]
        x = data[FEATURES].to_numpy(float)
        # Scale for numerical conditioning only; all hypothesis tests use column spans.
        x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)
        for signal, column in [('Reconstruction', 'shape_score'), ('Spikes', 'spike_shape_score')]:
            y = data[column].to_numpy()
            for group, features in dict(All=FEATURES, **GROUPS).items():
                included = [FEATURES.index(name) for name in features]
                others = [i for i in range(len(FEATURES)) if i not in included]
                reduced = np.column_stack([nuisance, x[:, others]])
                effect, p = partial_test(y, x[:, included], reduced, permutations)
                test_rows.append(dict(unit_index=unit.unit_index, signal=signal, group=group,
                                      trials=len(y), partial_r2=effect, permutation_p=p))
            scores = cross_validated_scores(x, y, ids, cfg, np.random.default_rng(cfg.seed + unit.unit_index))
            for model, score in scores.items():
                cv_rows.append(dict(unit_index=unit.unit_index, signal=signal, model=model,
                                    improvement_over_time=score, trials=len(y)))
    results = pd.DataFrame(test_rows)
    finite = results.permutation_p.notna()
    results.loc[finite, 'q'] = false_discovery_control(results.loc[finite, 'permutation_p'])
    results.to_csv(output / 'behavior_associations.csv', index=False)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(output / 'prediction_scores.csv', index=False)
    data = pd.concat(trial_rows, ignore_index=True)
    data.to_csv(output / 'independent_trial_scores.csv', index=False)
    pd.DataFrame(direction_rows).to_csv(output / 'response_direction_weights.csv', index=False)
    pd.DataFrame(audit).to_csv(output / 'eligibility.csv', index=False)
    behavior.merge(data[['recording_file', 'source_trial_row']].drop_duplicates(),
                   on=['recording_file', 'source_trial_row']).to_csv(output / 'behavior_trials.csv', index=False)
    cfg.unit_filters = load_unit_filters()
    cfg.resolved = dict(units_selected=len(units), units_tested=int(results.unit_index.nunique()),
                        scored_neuron_trials=len(data), source_fingerprint=str(cached['fingerprint']),
                        response_axis='Covariance of normalized response curves with upward UMAP-axis position, fit on original plotted trials only',
                        evaluation='All other assigned test trials; no plotted trial reused; omit next-cue overlap within 5 s',
                        signals='L2-normalized trial-mean-subtracted reconstructed counts and raw 50-ms spike counts',
                        predictors=GROUPS,
                        testing='Partial group association controlling other groups and local 20-trial blocks; Freedman-Lane residual permutations within blocks',
                        multiplicity='BH FDR across all tested unit x group x signal combinations',
                        prediction='Five-fold ridge CV over five-trial blocks, five repeats, adjacent-trial guard; compared with linear trial-time baseline',
                        interpretation='Same-trial behavioral association, not forecasting or causal attribution; no-response timestamps are not reaction times')
    OmegaConf.save(cfg, output / 'config.yaml')
    print(results.assign(significant=results.q.lt(.05)).groupby(['signal', 'group']).agg(
        tested=('unit_index', 'count'), significant=('significant', 'sum'), median_partial_r2=('partial_r2', 'median')).to_string())
    print('Examples:')
    print(results[results.unit_index.isin([163, 794, 642])].round(4).to_string(index=False))
    print('Example held-out predictions:')
    print(cv[cv.unit_index.isin([163, 794, 642])].round(4).to_string(index=False))
    from src.experiments.responses.dunl_direction_behavior_plot import draw
    draw(output, data, results, cv, units, counts, times)
