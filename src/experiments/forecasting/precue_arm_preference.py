"""Separate pre-cue arm-probability structure from history and upcoming-choice readouts."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, log_loss, pairwise_distances, r2_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.forecasting.trial_type_recurrence import label_agreement, nearest, ratio_interval

TARGETS = ['reward_probabilityL', 'reward_probabilityR', 'probability_difference',
           'past10_right_fraction', 'past10_reward_fraction', 'choice']


def causal_history(trials):
    """Shift on the complete original sequence; never bridge omitted/invalid trial rows."""
    trials = trials.sort_values('stored_trial_index').reset_index(drop=True)
    if not np.array_equal(trials.stored_trial_index, np.arange(len(trials))):
        raise ValueError('History requires the complete original trial sequence')
    valid = trials.usable & trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1])
    past = pd.DataFrame(index=trials.index)
    for side, label in [('left', 0), ('right', 1)]:
        chosen = valid & trials.animal_response.eq(label)
        past[side] = chosen.astype(float)
        past[f'{side}_reward'] = (chosen & trials.rewarded.eq(1)).astype(float)
        past[f'{side}_omission'] = (chosen & trials.rewarded.eq(0)).astype(float)
    past['valid'] = valid.astype(float)
    features = pd.concat([past.shift(1).rolling(n, min_periods=1).mean().fillna(0).add_prefix(f'past{n}_')
                          for n in [1, 10]], axis=1)
    features['past10_right_fraction'] = trials.animal_response.where(valid).shift(1).rolling(10, min_periods=10).mean()
    features['past10_reward_fraction'] = trials.rewarded.where(valid).shift(1).rolling(10, min_periods=10).mean()
    features['stored_trial_index'] = trials.stored_trial_index
    return features


def prepare(source):
    saved = OmegaConf.load(source / 'config.yaml')
    table = pd.read_csv(source / 'running_geometry/trial_coordinates.csv')
    original = pd.read_csv(source / 'coordinates.csv')
    if not table[['stored_trial_index', 'partition']].equals(original[['stored_trial_index', 'partition']]):
        raise ValueError('Running and latent trial rows differ')
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording identity changed')
        trials, _ = audit_trials(recording)
    history = causal_history(trials).set_index('stored_trial_index').loc[table.stored_trial_index]
    history_columns = [c for c in history if not c.endswith('_fraction')]
    for column in history:
        table[column] = history[column].to_numpy()
    table['probability_difference'] = table.reward_probabilityR - table.reward_probabilityL
    table['higher_probability_side'] = np.sign(table.probability_difference).astype(int) + 1
    # A fixed cubic time basis represents broad drift without using any target labels.
    time = table.goCue_start_time.to_numpy() / 3600
    time_features = np.column_stack([time, time**2, time**3])
    history_features = np.column_stack([time_features, history[history_columns].to_numpy()])
    with np.load(source / 'trial_features.npz') as saved_features:
        dynamic = saved_features['dynamic'][:, :32].astype(float)
        untrained = saved_features['untrained_dynamic'][:, :32].astype(float)
    with np.load(source / 'geometry_diagnostics/cache/projections.npz') as projections:
        table[['precue_umap_1', 'precue_umap_2']] = projections['pre']
    features = dict(dynamic=dynamic, untrained=untrained, time=time_features, history=history_features,
                    rate_speed=np.log1p(table[['pre_cue_rate_hz', 'pre_speed_cm_s']].to_numpy()),
                    history_dynamic=np.column_stack([history_features, dynamic]))
    if any(len(x) != len(table) or not np.isfinite(x).all() for x in features.values()):
        raise ValueError('Nonfinite or misaligned pre-cue features')
    if not np.allclose(table.window_start_s, table.goCue_start_time - 1):
        raise ValueError('Expected exact one-second pre-cue contexts')
    return table, features, history_columns


def metrics(y, prediction, binary):
    if binary:
        return dict(balanced_accuracy=balanced_accuracy_score(y, prediction >= .5),
                    auc=roc_auc_score(y, prediction), brier=np.mean((y - prediction)**2))
    return dict(r2=r2_score(y, prediction), mse=np.mean((y - prediction)**2))


def probes(table, features, cfg, output):
    scores, predictions, comparisons, cv_rows = [], [], [], []
    for target in TARGETS:
        y = table[target].to_numpy(float)
        fit = np.flatnonzero(table.partition.eq('probe') & np.isfinite(y))
        test = np.flatnonzero(table.partition.eq('test') & np.isfinite(y))
        groups = table.temporal_block.to_numpy()
        binary = target == 'choice'
        target_features = {k: v for k, v in features.items()
                           if not (target.startswith('past10') and k in ['history', 'history_dynamic'])}
        predicted = {}
        penalties = {}
        for name, values in target_features.items():
            if binary:
                estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
                grid = {'logisticregression__C': list(cfg.logistic_cs)}
                scoring = lambda model, x, z: -log_loss(z, model.predict_proba(x), labels=[0, 1])
            else:
                estimator = make_pipeline(StandardScaler(), Ridge())
                grid = {'ridge__alpha': list(cfg.ridge_alphas)}
                scoring = 'neg_mean_squared_error'
            search = GridSearchCV(estimator, grid, cv=LeaveOneGroupOut(), scoring=scoring,
                                  n_jobs=1, error_score='raise')
            search.fit(values[fit], y[fit], groups=groups[fit])
            predicted[name] = (search.predict_proba(values[test])[:, 1] if binary else search.predict(values[test]))
            penalties[name] = next(iter(search.best_params_.values()))
            for params, score in zip(search.cv_results_['params'], search.cv_results_['mean_test_score']):
                cv_rows.append(dict(target=target, representation=name, penalty=next(iter(params.values())),
                                    validation_loss=-score))
        predicted['fit_mean'] = np.full(len(test), y[fit].mean())
        point = {name: metrics(y[test], p, binary) for name, p in predicted.items()}
        boot = {name: {metric: [] for metric in values} for name, values in point.items()}
        pairs = [('dynamic', 'untrained'), ('dynamic', 'time'), ('dynamic', 'rate_speed')]
        if 'history' in predicted:
            pairs += [('dynamic', 'history'), ('history_dynamic', 'history')]
        paired = {pair: [] for pair in pairs}
        blocks = np.unique(groups[test])
        by_block = {b: np.flatnonzero(groups[test] == b) for b in blocks}
        rng = np.random.default_rng(cfg.seed)
        for _ in range(cfg.bootstrap_repeats):
            ids = np.concatenate([by_block[b] for b in rng.choice(blocks, len(blocks), replace=True)])
            observed = y[test][ids]
            if len(np.unique(observed)) < 2:
                continue
            values = {name: metrics(observed, p[ids], binary) for name, p in predicted.items()}
            for name, result in values.items():
                for metric, value in result.items():
                    boot[name][metric].append(value)
            for pair in pairs:
                metric = 'brier' if binary else 'mse'
                paired[pair].append(values[pair[1]][metric] - values[pair[0]][metric])
        for name, values in point.items():
            row = dict(target=target, representation=name, fit_trials=len(fit), test_trials=len(test),
                       regularization=penalties.get(name, np.nan), **values)
            for metric in values:
                row[f'{metric}_low'], row[f'{metric}_high'] = np.quantile(boot[name][metric], [.025, .975])
            scores.append(row)
            predictions.extend(dict(target=target, representation=name, stored_trial_index=int(table.stored_trial_index.iloc[i]),
                                    temporal_block=int(groups[i]), actual=y[i], prediction=p)
                               for i, p in zip(test, predicted[name]))
        for pair, values in paired.items():
            metric = 'brier' if binary else 'mse'
            low, high = np.quantile(values, [.025, .975])
            comparisons.append(dict(target=target, model=pair[0], control=pair[1], metric=f'reduction_in_{metric}',
                                    improvement=point[pair[1]][metric]-point[pair[0]][metric], ci_low=low, ci_high=high))
        print(f'{target}: trained {point["dynamic"]}; {len(fit)} fit / {len(test)} test', flush=True)
    scores = pd.DataFrame(scores)
    scores.to_csv(output / 'probe_scores.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'probe_predictions.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output / 'paired_comparisons.csv', index=False)
    pd.DataFrame(cv_rows).to_csv(output / 'regularization_cv.csv', index=False)
    return scores


def enrichment(table, features, cfg, output):
    times = table.goCue_start_time.to_numpy()
    gap = abs(times[:, None] - times[None, :])
    eligible = (gap >= cfg.minimum_trial_gap_s) & (gap <= cfg.maximum_trial_gap_s)
    distances = {name: pairwise_distances(features[name], metric='cosine') for name in ['dynamic', 'untrained']}
    distances['time'] = gap
    neighbors = {name: nearest(distance, eligible, cfg.neighbors) for name, distance in distances.items()}
    blocks = ((times - times.min()) // cfg.label_shift_block_s).astype(int)
    groups = ((times - times.min()) // 120).astype(int)
    rng = np.random.default_rng(cfg.seed)
    permutations = []
    for _ in range(cfg.label_shift_repeats):
        ids = np.arange(len(table))
        for b in np.unique(blocks):
            rows = np.flatnonzero(blocks == b)
            ids[rows] = np.roll(rows, rng.integers(len(rows)))
        permutations.append(ids)
    results = []
    for target in ['reward_probabilityL', 'reward_probabilityR', 'higher_probability_side', 'choice']:
        labels = pd.factorize(table[target], sort=True)[0]
        for name, indices in neighbors.items():
            observed, chance = label_agreement(labels, eligible, indices)
            ratio = observed.mean() / chance.mean()
            low, high = ratio_interval(observed, chance, groups, cfg)
            null = []
            for permutation in permutations:
                a, b = label_agreement(labels[permutation], eligible, indices)
                null.append(a.mean() / b.mean())
            tail = (1 + np.sum(np.asarray(null) >= ratio - 1e-12)) / (len(null) + 1)
            results.append(dict(target=target, representation=name, trials=len(table), observed=observed.mean(),
                                chance=chance.mean(), enrichment=ratio, ci_low=low, ci_high=high, shift_tail=tail))
        print(f'Pre-cue neighbors: {target}', flush=True)
    results = pd.DataFrame(results)
    order = np.argsort(results.shift_tail.to_numpy())
    q = np.minimum.accumulate((results.shift_tail.to_numpy()[order] * len(results) / np.arange(1, len(results)+1))[::-1])[::-1].clip(0, 1)
    results.loc[results.index[order], 'shift_q_bh'] = q
    results.to_csv(output / 'neighbor_enrichment.csv', index=False)
    return results


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    table, features, history_columns = prepare(source)
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / 'trial_metadata.csv', index=False)
    table.groupby(['reward_probabilityL', 'reward_probabilityR']).agg(
        trials=('choice', 'size'), right_choice_fraction=('choice', 'mean'), reward_fraction=('reward', 'mean')
    ).to_csv(output / 'behavior_by_probability.csv')
    scores = probes(table, features, cfg, output)
    neighbors = enrichment(table, features, cfg, output)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(feature_window='[-1, 0) seconds relative to cue; 32D original states; saved pre-cue UMAP for display only',
                    history_features=history_columns, time_basis='time in hours and powers 2, 3; each scaler fitted within probe CV',
                    partitions='Original +/-1s trial partitions retained; no encoder train rows used to fit readouts',
                    readout_selection='Leave-one-temporal-block-out CV on probe rows only; logistic log-loss / ridge MSE',
                    uncertainty='Pointwise 95% paired test-block bootstrap conditional on fitted readouts; exploratory, not multiplicity adjusted',
                    neighbors='Descriptive all-trial cosine neighbors 2-10 minutes away; per-query eligible prevalence baseline; local block label rotations; BH across 12 tests',
                    interpretation='Programmed reward probabilities, not bait availability or subjective value. History precedes the cue; no current outcome or chosen-side probability is an input.',
                    source_features_sha256=sha256(source / 'trial_features.npz'),
                    source_coordinates_sha256=sha256(source / 'coordinates.csv'))
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.precue_arm_preference_plots import plot_results
    plot_results(table, scores, neighbors, output)
    print(f'Saved pre-cue arm preference analysis: {output}', flush=True)
