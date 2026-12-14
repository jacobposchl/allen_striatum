"""Nested blocked decoding of fixed-model response-family sequences."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import r2_score, accuracy_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TARGETS = {
    'outcome': 'Current reward / omission',
    'choice': 'Current left / right choice',
    'condition': 'Current choice × outcome',
    'next_choice': 'Next-trial left / right choice',
    'previous_reward': 'Previous-trial reward / omission',
    'previous_choice': 'Previous-trial left / right choice',
    'reward_history': 'Reward fraction in previous 5 trials',
    'choice_history': 'Right-choice fraction in previous 5 trials',
    'next_outcome': 'Next-trial reward / omission',
}
MODELS = {'dummy': 'Training-only constant', 'frequencies': 'Population family frequencies',
          'neurons': 'Individual neuron families', 'context': 'Behavior / context',
          'combined': 'Behavior + neuron families'}


def prepare(cfg):
    source = Path(cfg.source)
    sequences = pd.read_csv(source / 'local_response_validation/response_family_sequences.csv').sort_values('id')
    mapping = pd.read_csv(source / 'local_response_validation/response_family_sequence_trials.csv')
    trials = pd.read_csv(source / 'recordings/2024-12-10/trials.csv').set_index('stored_trial_index')
    trials = trials.loc[mapping.stored_trial_index].reset_index()
    columns = [f'trial_{i + 1}' for i in range(len(trials))]
    states = sequences[columns].to_numpy().T
    if not np.isin(states, np.arange(1, 7)).all() or trials.stored_trial_index.duplicated().any():
        raise ValueError('Invalid response-family assignments or duplicate trials.')
    assert np.all(np.diff(trials.stored_trial_index) > 0)
    assert np.allclose(trials.onset_s, mapping.onset_s)
    assert np.array_equal(trials.condition, mapping.condition)
    one_hot = np.eye(6, dtype=np.float64)[states.astype(int) - 1]
    neural = one_hot.reshape(len(trials), -1)
    frequencies = one_hot.mean(axis=1)
    assert np.allclose(frequencies.sum(axis=1), 1)
    ids = trials.stored_trial_index.to_numpy()
    right = pd.Series(trials.animal_response.to_numpy(), index=ids)
    reward = pd.Series(trials.rewarded.to_numpy(dtype=float), index=ids)
    prior_choice = np.array([right.reindex(ids - k).to_numpy() for k in range(1, cfg.history_trials + 1)]).T
    prior_reward = np.array([reward.reindex(ids - k).to_numpy() for k in range(1, cfg.history_trials + 1)]).T
    next_choice = right.reindex(ids + 1).to_numpy()
    next_time = pd.Series(trials.choice_time.to_numpy(), index=ids).reindex(ids + 1).to_numpy()
    next_choice[next_time <= trials.onset_s.to_numpy() + 3] = np.nan
    next_outcome = reward.reindex(ids + 1).to_numpy()
    next_outcome_time = pd.Series(trials.outcome_time.to_numpy(), index=ids).reindex(ids + 1).to_numpy()
    next_outcome[~np.isfinite(next_outcome_time) | (next_outcome_time <= trials.onset_s.to_numpy() + 3)] = np.nan
    targets = dict(outcome=reward.to_numpy(), choice=right.to_numpy(),
                   condition=2 * right.to_numpy() + reward.to_numpy(), next_choice=next_choice,
                   previous_reward=prior_reward[:, 0], previous_choice=prior_choice[:, 0],
                   reward_history=prior_reward.mean(axis=1), choice_history=prior_choice.mean(axis=1),
                   next_outcome=next_outcome)
    context = pd.DataFrame(dict(time=trials.onset_s / 60, duration=trials.bout_duration_s,
        reaction_time=trials.onset_s - trials.goCue_start_time, right=right.to_numpy(), reward=reward.to_numpy(),
        interaction=right.to_numpy() * reward.to_numpy(), previous_choice=prior_choice[:, 0],
        previous_reward=prior_reward[:, 0], choice_history=prior_choice.mean(axis=1),
        reward_history=prior_reward.mean(axis=1), probability_left=trials.reward_probabilityL,
        probability_right=trials.reward_probabilityR))
    context['time_squared'] = context.time ** 2
    context['time_cubed'] = context.time ** 3
    common = ['time', 'time_squared', 'time_cubed', 'duration', 'reaction_time', 'probability_left', 'probability_right']
    past = ['previous_choice', 'previous_reward', 'choice_history', 'reward_history']
    current = ['right', 'reward', 'interaction']
    fields = {key: common + (past if key in ('outcome', 'choice', 'condition') else current) for key in targets}
    fields['outcome'] = fields['outcome'] + ['right']
    fields['next_choice'] = fields['next_choice'] + past
    fields['next_outcome'] = fields['next_outcome'] + past
    return trials, neural, frequencies, context, fields, targets


def purged_training(candidates, test, ids, history):
    """Conservatively separate all [trial-history, trial+1] data footprints."""
    first, last = ids[test].min() - history, ids[test].max() + 1
    allowed = (ids[candidates] + 1 < first) | (ids[candidates] - history > last)
    train = candidates[allowed]
    assert not np.intersect1d(train, test).size
    assert np.all((ids[train] + 1 < first) | (ids[train] - history > last))
    return train


def fitted_model(x, y, train, alpha, regression):
    estimator = Ridge(alpha=float(alpha)) if regression else RidgeClassifier(alpha=float(alpha), class_weight='balanced')
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), estimator)
    return model.fit(x[train], y[train])


def score(y, prediction, regression):
    if regression:
        return r2_score(y, prediction)
    y, prediction = np.asarray(y), np.asarray(prediction)
    return np.mean([np.mean(prediction[y == label] == label) for label in np.unique(y)])


def select_alpha(x, y, train, ids, cfg, regression):
    results = []
    for alpha in cfg.ridge_alphas:
        actual, predicted = [], []
        for test in np.array_split(train, cfg.inner_folds):
            fitting = purged_training(train, test, ids, cfg.history_trials)
            if len(fitting) < 25 or (not regression and len(np.unique(y[fitting])) != len(np.unique(y[train]))):
                raise ValueError('Insufficient inner-fold support.')
            model = fitted_model(x, y, fitting, alpha, regression)
            prediction = model.predict(x[test])
            # MSE remains defined for inner folds with nearly constant history targets.
            actual.extend(y[test])
            predicted.extend(prediction)
        # Pool inner predictions: some local choice blocks contain only one side.
        results.append(-mean_squared_error(actual, predicted) if regression else score(actual, predicted, False))
    return cfg.ridge_alphas[int(np.argmax(results))]


def summarize(predictions, cfg):
    records, gains = [], []
    rng = np.random.default_rng(cfg.seed)
    for target, data in predictions.groupby('target', sort=False):
        wide = data.pivot(index='trial_id', columns='model', values='prediction')
        truth = data.drop_duplicates('trial_id').set_index('trial_id').loc[wide.index]
        y = truth.observed.to_numpy()
        regression = target.endswith('_history')
        # Resample contiguous trial blocks separately within each outer fold.
        samples = []
        for _ in range(cfg.bootstrap_repeats):
            chosen = []
            for fold in sorted(truth.fold.unique()):
                rows = np.flatnonzero(truth.fold.to_numpy() == fold)
                blocks = [rows[j:j + cfg.bootstrap_block_trials] for j in range(0, len(rows), cfg.bootstrap_block_trials)]
                chosen.extend(np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]))
            samples.append(np.asarray(chosen))
        boot = {}
        for model in MODELS:
            p = wide[model].to_numpy()
            values = np.array([score(y[index], p[index], regression) for index in samples])
            boot[model] = values
            records.append(dict(target=target, model=model, trials=len(y),
                                metric='R2' if regression else 'balanced_accuracy',
                                score=score(y, p, regression), low=np.quantile(values, .025),
                                high=np.quantile(values, .975),
                                accuracy=np.nan if regression else accuracy_score(y, p)))
        for model, baseline in [('neurons', 'frequencies'), ('combined', 'context')]:
            values = boot[model] - boot[baseline]
            gains.append(dict(target=target, comparison=f'{model} minus {baseline}',
                              gain=score(y, wide[model], regression) - score(y, wide[baseline], regression),
                              low=np.quantile(values, .025), high=np.quantile(values, .975)))
    return pd.DataFrame(records), pd.DataFrame(gains)


def run(cfg, target_names=None):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials, neural, frequencies, context, fields, targets = prepare(cfg)
    ids = trials.stored_trial_index.to_numpy()
    folds = np.array_split(np.arange(len(trials)), cfg.folds)
    records, audits, fold_scores = [], [], []
    for target, y in targets.items():
        if target_names is not None and target not in target_names:
            continue
        regression = target.endswith('_history')
        eligible = np.flatnonzero(np.isfinite(y))
        behavior = context[fields[target]].to_numpy()
        designs = dict(frequencies=frequencies, neurons=neural, context=behavior,
                       combined=np.column_stack([behavior, neural]))
        print(f'{TARGETS[target]}: {len(eligible)} eligible trials.', flush=True)
        for number, block in enumerate(folds, 1):
            test = np.intersect1d(block, eligible)
            train = purged_training(eligible, block, ids, cfg.history_trials)
            if not len(test) or len(train) < 100:
                raise ValueError('Insufficient outer-fold support.')
            if not regression and set(np.unique(y[train])) != set(np.unique(y[eligible])):
                raise ValueError('A target class is absent from an outer training fold.')
            audits.append(dict(target=target, fold=number, training_trials=len(train), test_trials=len(test),
                               test_start=int(ids[block[0]]), test_end=int(ids[block[-1]])))
            for name in MODELS:
                alpha = np.nan
                if name == 'dummy':
                    constant = y[train].mean() if regression else np.bincount(y[train].astype(int)).argmax()
                    prediction = np.full(len(test), constant)
                else:
                    x = designs[name]
                    alpha = select_alpha(x, y, train, ids, cfg, regression)
                    prediction = fitted_model(x, y, train, alpha, regression).predict(x[test])
                assert np.isfinite(prediction).all()
                fold_scores.append(dict(target=target, fold=number, model=name, alpha=alpha,
                                        score=score(y[test], prediction, regression)))
                records.extend(dict(target=target, model=name, fold=number, trial_id=int(ids[index]),
                                    observed=float(actual), prediction=float(predicted))
                               for index, actual, predicted in zip(test, y[test], prediction))
        print(f'  Completed {cfg.folds} outer folds with nested regularization selection.', flush=True)
    predictions = pd.DataFrame(records)
    audit_frame, fold_frame = pd.DataFrame(audits), pd.DataFrame(fold_scores)
    if target_names is not None:
        # Preserve existing out-of-fold predictions when adding a new target.
        for name, frame in [('predictions', predictions), ('fold_audit', audit_frame), ('fold_scores', fold_frame)]:
            previous = pd.read_csv(output / f'{name}.csv')
            merged = pd.concat([previous[~previous.target.isin(target_names)], frame], ignore_index=True)
            if name == 'predictions':
                predictions = merged
            elif name == 'fold_audit':
                audit_frame = merged
            else:
                fold_frame = merged
    for (target, model), data in predictions.groupby(['target', 'model']):
        assert data.trial_id.is_unique
        assert len(data) == np.isfinite(targets[target]).sum()
    print('Calculating paired recording-block uncertainty intervals.', flush=True)
    summary, gains = summarize(predictions, cfg)
    for name, frame in [('predictions', predictions), ('scores', summary), ('paired_gains', gains),
                        ('fold_scores', fold_frame), ('fold_audit', audit_frame)]:
        frame.to_csv(output / f'{name}.csv', index=False)
    pd.DataFrame([dict(target=target, context_features=', '.join(columns)) for target, columns in fields.items()]).to_csv(
        output / 'context_features.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.reconstruction.response_family_decoding_plots import plot
    plot(cfg, summary, gains)
    print(summary.pivot(index='target', columns='model', values='score').round(3).to_string(), flush=True)
    print(f'Completed: {output}', flush=True)
