"""Frozen-template task transfer and fold-local target-session decoding."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import confusion_matrix

from src.data.recording import Recording
from src.data.task import read_trials
from src.experiments.reconstruction.response_template_transfer import nearest_templates
from src.experiments.reconstruction.validation_data import training_normalization
from src.experiments.reconstruction.response_family_decoding import TARGETS, fitted_model, purged_training, score


MODELS = {
    'source_frequencies': 'December 10 decoder → April 9',
    'target_frequencies': 'April 9 decoder · family frequencies',
    'target_neurons': 'April 9 decoder · individual neurons',
    'context': 'April 9 behavior / context',
    'combined': 'April 9 context + family frequencies',
    'constant': 'April 9 training constant',
}


def behavior_targets(trials, full, history):
    ids = trials.stored_trial_index.to_numpy()
    full = full.set_index('stored_trial_index')
    valid = (full.animal_response.isin([0, 1]) & full.rewarded.isin([0, 1]) &
             full.auto_waterL.eq(0) & full.auto_waterR.eq(0))
    right = full.animal_response.where(valid).astype(float)
    reward = full.rewarded.where(valid).astype(float)
    past_right = np.array([right.reindex(ids - k).to_numpy() for k in range(1, history + 1)]).T
    past_reward = np.array([reward.reindex(ids - k).to_numpy() for k in range(1, history + 1)]).T
    current_right, current_reward = right.reindex(ids).to_numpy(), reward.reindex(ids).to_numpy()
    next_right, next_reward = right.reindex(ids + 1).to_numpy(), reward.reindex(ids + 1).to_numpy()
    next_cue = full.goCue_start_time.reindex(ids + 1).to_numpy()
    next_event = full.outcome_time.reindex(ids + 1).to_numpy()
    end = trials.onset_s.to_numpy() + 3
    future_ok = (next_cue > end) & (next_event > end) & np.isfinite(next_event)
    next_right[~future_ok], next_reward[~future_ok] = np.nan, np.nan
    targets = dict(outcome=current_reward, choice=current_right, condition=2 * current_right + current_reward,
        next_choice=next_right, next_outcome=next_reward, previous_reward=past_reward[:, 0],
        previous_choice=past_right[:, 0], reward_history=past_reward.mean(1), choice_history=past_right.mean(1))
    context = pd.DataFrame(dict(time=trials.onset_s / 60, duration=trials.bout_duration_s,
        reaction_time=trials.onset_s - trials.goCue_start_time, right=current_right, reward=current_reward,
        interaction=current_right * current_reward, previous_choice=past_right[:, 0],
        previous_reward=past_reward[:, 0], choice_history=past_right.mean(1), reward_history=past_reward.mean(1),
        probability_left=trials.reward_probabilityL, probability_right=trials.reward_probabilityR))
    context['time_squared'], context['time_cubed'] = context.time ** 2, context.time ** 3
    common = ['time', 'time_squared', 'time_cubed', 'duration', 'reaction_time', 'probability_left', 'probability_right']
    past = ['previous_choice', 'previous_reward', 'choice_history', 'reward_history']
    fields = {key: common + (past if key in ['outcome', 'choice', 'condition'] else ['right', 'reward', 'interaction']) for key in targets}
    fields['outcome'] += ['right']
    for key in ['next_choice', 'next_outcome']:
        fields[key] += past
    np.testing.assert_array_equal(current_reward, trials.rewarded)
    np.testing.assert_array_equal(current_right, trials.animal_response)
    return targets, context, fields


def load_data(cfg, session, target):
    directory = Path(cfg.data_run if target else cfg.reference)
    trials = pd.read_csv(directory / 'recordings' / session / 'trials.csv')
    units = pd.read_csv(directory / 'recordings' / session / 'units.csv')
    inventory = pd.read_csv(Path(cfg.data_run) / 'recordings.csv').set_index('session')
    with Recording(inventory.loc[session, 'source_path']) as recording:
        if recording.identity != inventory.loc[session, 'source_identity']:
            raise ValueError('Behavioral source differs from cached data.')
        origin = float(recording.info['origin_s'])
        full = read_trials(recording, origin)
        baseline_counts = None
        if target:
            settings = OmegaConf.load(Path(cfg.reference) / 'config.yaml').data
            edges = trials.onset_s.to_numpy()[:, None] + [settings.baseline_start_s, settings.baseline_stop_s]
            baseline_counts = np.empty((len(trials), len(units)), np.float32)
            for column, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row)) - origin
                baseline_counts[:, column] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1).ravel()
    targets, context, fields = behavior_targets(trials, full, cfg.history_trials)
    if target:
        with np.load(directory / 'cache' / f'{session}.npz') as cache:
            counts = cache['counts'].astype(np.float32)
        return trials, units, targets, context, fields, counts, baseline_counts
    assignments = pd.read_csv(Path(cfg.template_run) / session / 'assignments.csv')
    states = assignments.pivot(index='trial_id', columns='unit_id', values='family').reindex(
        index=trials.stored_trial_index, columns=units.id).to_numpy()
    if not np.isin(states, np.arange(1, 7)).all():
        raise ValueError('Source assignments do not cover the source trial/unit table.')
    frequencies = np.stack([(states == k).mean(1) for k in range(1, 7)], axis=1)
    return trials, units, targets, context, fields, frequencies


def summarize(predictions, cfg):
    records, gains = [], []
    rng = np.random.default_rng(cfg.seed)
    for target, rows in predictions.groupby('target', sort=False):
        wide = rows.pivot(index='trial_id', columns='model', values='prediction')
        truth = rows.drop_duplicates('trial_id').set_index('trial_id').loc[wide.index]
        y = truth.observed.to_numpy()
        regression = target.endswith('_history')
        draws = []
        for _ in range(cfg.bootstrap_repeats):
            chosen = []
            for fold in sorted(truth.fold.unique()):
                available = np.flatnonzero(truth.fold.to_numpy() == fold)
                block_id = truth.index.to_numpy()[available] // cfg.bootstrap_block_trials
                blocks = [available[block_id == key] for key in np.unique(block_id)]
                chosen.extend(np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]))
            draws.append(np.asarray(chosen))
        boot = {}
        for model in MODELS:
            p = wide[model].to_numpy()
            boot[model] = np.array([score(y[index], p[index], regression) for index in draws])
            records.append(dict(target=target, model=model, trials=len(y), score=score(y, p, regression),
                                low=np.quantile(boot[model], .025), high=np.quantile(boot[model], .975),
                                metric='R2' if regression else 'balanced_accuracy'))
        for model, baseline in [('target_neurons', 'target_frequencies'), ('combined', 'context'),
                                 ('target_frequencies', 'source_frequencies')]:
            difference = boot[model] - boot[baseline]
            gains.append(dict(target=target, comparison=f'{model} minus {baseline}',
                              gain=score(y, wide[model], regression) - score(y, wide[baseline], regression),
                              low=np.quantile(difference, .025), high=np.quantile(difference, .975)))
    return pd.DataFrame(records), pd.DataFrame(gains)


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    template_frame = pd.read_csv(Path(cfg.reference) / 'conditional_response_groups/response_templates.csv')
    templates = template_frame.iloc[:, 1:].to_numpy(np.float32).T
    data_cfg = OmegaConf.load(Path(cfg.reference) / 'config.yaml').data
    src_trials, _, src_y, _, _, src_x = load_data(cfg, cfg.source_session, False)
    trials, units, targets, context, fields, counts, baseline_counts = load_data(cfg, cfg.target_session, True)
    source_models, source_audit = {}, []
    for target in TARGETS:
        eligible = np.flatnonzero(src_trials.split.eq('train').to_numpy() & np.isfinite(src_y[target]))
        source_models[target] = fitted_model(src_x, src_y[target], eligible, cfg.ridge_alpha, target.endswith('_history'))
        source_audit.append(dict(target=target, training_trials=len(eligible), alpha=cfg.ridge_alpha))
    ids = trials.stored_trial_index.to_numpy()
    predictions, audits, feature_frames = [], [], []
    for fold, test in enumerate(np.array_split(np.arange(len(trials)), cfg.folds), 1):
        fitting = purged_training(np.arange(len(trials)), test, ids, cfg.history_trials)
        # Also forbid raw baseline/response overlap even across tightly spaced trials.
        low, high = trials.onset_s.to_numpy() - 2, trials.onset_s.to_numpy() + 3
        overlap = ((low[:, None] < high[test]) & (high[:, None] > low[test])).any(1)
        fitting = fitting[~overlap[fitting]]
        train_mask = np.zeros(len(trials), bool)
        train_mask[fitting] = True
        _, scale, normalized = training_normalization(counts, baseline_counts, train_mask, data_cfg)
        states = nearest_templates(normalized, templates)[0]
        one_hot = np.eye(6, dtype=float)[states]
        frequencies, neuron_features = one_hot.mean(1), one_hot.reshape(len(trials), -1)
        np.testing.assert_allclose(frequencies.sum(1), 1)
        saved = trials.loc[test, ['stored_trial_index', 'onset_s', 'condition']].copy()
        saved.insert(0, 'fold', fold)
        for k in range(6):
            saved[f'R{k + 1}'] = frequencies[test, k]
        feature_frames.append(saved)
        for target, y in targets.items():
            regression = target.endswith('_history')
            train = fitting[np.isfinite(y[fitting])]
            held = test[np.isfinite(y[test])]
            behavior = context[fields[target]].to_numpy()
            designs = dict(target_frequencies=frequencies, target_neurons=neuron_features,
                           context=behavior, combined=np.column_stack([behavior, frequencies]))
            if not regression and set(np.unique(y[train])) != set(np.unique(y[np.isfinite(y)])):
                raise ValueError(f'Missing training class: {target}, fold {fold}')
            audits.append(dict(target=target, fold=fold, training_trials=len(train), test_trials=len(held),
                               normalization_trials=len(fitting), first_test=int(ids[test[0]]), last_test=int(ids[test[-1]])))
            for model_name in MODELS:
                if model_name == 'source_frequencies':
                    prediction = source_models[target].predict(frequencies[held])
                elif model_name == 'constant':
                    value = y[train].mean() if regression else np.bincount(y[train].astype(int)).argmax()
                    prediction = np.full(len(held), value)
                else:
                    model = fitted_model(designs[model_name], y, train, cfg.ridge_alpha, regression)
                    prediction = model.predict(designs[model_name][held])
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite held-out task predictions.')
                predictions.extend(dict(target=target, model=model_name, fold=fold, trial_id=int(ids[index]),
                    observed=float(actual), prediction=float(predicted)) for index, actual, predicted in zip(held, y[held], prediction))
        print(f'Fold {fold}: {len(fitting)} normalization trials; {len(test)} test trials; all 9 targets completed.', flush=True)
    predictions = pd.DataFrame(predictions)
    for (target, model), group in predictions.groupby(['target', 'model']):
        assert group.trial_id.is_unique and len(group) == np.isfinite(targets[target]).sum()
    print('Estimating uncertainty from recording-time blocks.', flush=True)
    summary, gains = summarize(predictions, cfg)
    matrix_rows = []
    for (target, model), group in predictions.groupby(['target', 'model']):
        if target.endswith('_history'):
            continue
        labels = [0, 1, 2, 3] if target == 'condition' else [0, 1]
        matrix = confusion_matrix(group.observed, group.prediction, labels=labels)
        for i in labels:
            for j in labels:
                matrix_rows.append(dict(target=target, model=model, observed=i, predicted=j,
                    count=matrix[i, j], fraction=matrix[i, j] / matrix[i].sum()))
    for name, frame in [('predictions', predictions), ('scores', summary), ('paired_gains', gains),
                        ('fold_audit', pd.DataFrame(audits)), ('source_decoder_training', pd.DataFrame(source_audit)),
                        ('heldout_family_frequencies', pd.concat(feature_frames)), ('confusion_matrices', pd.DataFrame(matrix_rows))]:
        frame.to_csv(output / f'{name}.csv', index=False)
    pd.DataFrame([dict(target=k, fields=', '.join(v)) for k, v in fields.items()]).to_csv(output / 'context_features.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.reconstruction.template_task_transfer_plots import plot
    plot(cfg, summary, gains, predictions)
    print(summary.pivot(index='target', columns='model', values='score').round(3).to_string(), flush=True)
    print(f'Completed: {output}', flush=True)
