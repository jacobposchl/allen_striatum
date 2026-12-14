"""Held-out neuron sequence perturbations and refitted family-merging controls."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.reconstruction.template_task_transfer import load_data
from src.experiments.reconstruction.response_template_transfer import nearest_templates
from src.experiments.reconstruction.validation_data import training_normalization
from src.experiments.reconstruction.response_family_decoding import fitted_model, purged_training, score


def linear_parameters(model):
    """Return coefficients in original one-hot units, undoing standardization."""
    scaler = model.named_steps['standardscaler']
    estimator = model.named_steps['ridgeclassifier']
    weights = estimator.coef_ / scaler.scale_
    intercept = estimator.intercept_ - weights @ scaler.mean_
    return weights, intercept, estimator.classes_


def predict_scores(values, classes):
    if len(classes) == 2:
        return classes[(values[..., 0] > 0).astype(int)]
    return classes[values.argmax(-1)]


def shifted_neuron_predictions(states, weights, intercept, classes, shifts):
    """Shift one neuron's whole categorical sequence, leaving all others intact."""
    n_trials, n_units = states.shape
    weights = weights.reshape(len(intercept), n_units, 6)
    contribution = np.moveaxis(weights[:, np.arange(n_units)[None, :], states], 0, -1)
    original = contribution.sum(1) + intercept
    predictions = []
    for shift in shifts:
        donor = (np.arange(n_trials) - shift) % n_trials
        modified = original[:, None, :] - contribution + contribution[donor]
        predictions.append(predict_scores(modified, classes))
    return original, np.stack(predictions)  # repeat × trial × neuron


def merged_features(states, first, second):
    merged = np.where(states == second, first, states)
    return np.eye(6)[merged].reshape(len(states), -1)


def run(cfg, decoding):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials, units, targets, _, _, counts, baseline_counts = load_data(decoding, decoding.target_session, True)
    data_cfg = OmegaConf.load(Path(decoding.reference) / 'config.yaml').data
    frame = pd.read_csv(Path(decoding.reference) / 'conditional_response_groups/response_templates.csv')
    templates = frame.iloc[:, 1:].to_numpy(np.float32).T
    ids = trials.stored_trial_index.to_numpy()
    previous = pd.read_csv(Path(decoding.output) / 'predictions.csv')
    rng = np.random.default_rng(cfg.seed)
    neuron_rows, coefficient_rows, merge_predictions, fold_rows, state_rows = [], [], [], [], []
    # Sum class-specific correct counts over held-out folds; this reproduces global balanced accuracy.
    totals = {target: dict(correct=np.zeros((cfg.shift_repeats, len(units), 4)), count=np.zeros(4),
                           original=np.zeros(4)) for target in cfg.targets}
    for fold, test in enumerate(np.array_split(np.arange(len(trials)), decoding.folds), 1):
        fitting = purged_training(np.arange(len(trials)), test, ids, decoding.history_trials)
        low, high = trials.onset_s.to_numpy() - 2, trials.onset_s.to_numpy() + 3
        overlap = ((low[:, None] < high[test]) & (high[:, None] > low[test])).any(1)
        fitting = fitting[~overlap[fitting]]
        train_mask = np.zeros(len(trials), bool)
        train_mask[fitting] = True
        _, _, normalized = training_normalization(counts, baseline_counts, train_mask, data_cfg)
        states = nearest_templates(normalized, templates)[0]
        features = np.eye(6)[states].reshape(len(trials), -1)
        state_rows.append(pd.DataFrame(dict(trial_id=np.repeat(ids[test], len(units)),
            unit_id=np.tile(units.id, len(test)), family=(states[test] + 1).ravel(), fold=fold)))
        shifts = rng.integers(cfg.minimum_shift_trials, len(test) - cfg.minimum_shift_trials + 1,
                              cfg.shift_repeats)
        for target in cfg.targets:
            y = targets[target]
            if not np.isfinite(y).all():
                raise ValueError('This analysis requires complete current-trial targets.')
            model = fitted_model(features, y, fitting, decoding.ridge_alpha, False)
            weights, intercept, classes = linear_parameters(model)
            values, shifted = shifted_neuron_predictions(states[test], weights, intercept, classes, shifts)
            prediction = predict_scores(values, classes)
            np.testing.assert_array_equal(prediction, model.predict(features[test]))
            saved = previous[(previous.target == target) & (previous.model == 'target_neurons')].set_index('trial_id')
            np.testing.assert_array_equal(prediction, saved.loc[ids[test], 'prediction'])
            baseline = score(y[test], prediction, False)
            fold_effect = np.zeros((cfg.shift_repeats, len(units)))
            for label in classes.astype(int):
                mask = y[test] == label
                correct = (shifted[:, mask] == label).sum(1)
                totals[target]['correct'][:, :, label] += correct
                totals[target]['count'][label] += mask.sum()
                totals[target]['original'][label] += (prediction[mask] == label).sum()
                fold_effect += correct / mask.sum() / len(classes)
            for j, unit in enumerate(units.itertuples()):
                fold_rows.append(dict(target=target, fold=fold, unit_id=unit.id,
                    accuracy_drop=baseline - fold_effect[:, j].mean()))
            # For binary targets, report family preference relative to that neuron's training-average state.
            if len(classes) == 2:
                raw = weights.reshape(len(units), 6)
                occupancy = np.eye(6)[states[fitting]].mean(0)
                centered = raw - (raw * occupancy).sum(1, keepdims=True)
                for j, unit in enumerate(units.itertuples()):
                    for family in range(6):
                        coefficient_rows.append(dict(target=target, fold=fold, unit_id=unit.id,
                            family=family + 1, coefficient=centered[j, family],
                            training_fraction=occupancy[j, family]))
            for first, second in combinations(range(6), 2):
                merged = merged_features(states, first, second)
                reduced = fitted_model(merged, y, fitting, decoding.ridge_alpha, False)
                predicted = reduced.predict(merged[test])
                merge_predictions.extend(dict(target=target, fold=fold, first=first + 1, second=second + 1,
                    trial_id=int(ids[t]), observed=y[t], original=p, merged=q)
                    for t, p, q in zip(test, prediction, predicted))
            print(f'Fold {fold}/{decoding.folds}: {target}, original balanced accuracy {baseline:.3f}; attribution complete.', flush=True)
    folds = pd.DataFrame(fold_rows)
    for target in cfg.targets:
        total = totals[target]
        present = total['count'] > 0
        original = (total['original'][present] / total['count'][present]).mean()
        effects = original - (total['correct'][:, :, present] / total['count'][present]).mean(-1)
        for j, unit in enumerate(units.itertuples()):
            by_fold = folds[(folds.target == target) & (folds.unit_id == unit.id)].accuracy_drop
            neuron_rows.append(dict(target=target, unit_id=unit.id, region=unit.ccf_acronym,
                cell_type=unit.label, firing_rate_hz=unit.firing_rate, accuracy_drop=effects[:, j].mean(),
                shuffle_sd=effects[:, j].std(), positive_folds=int((by_fold > 0).sum()),
                original_accuracy=original))
    neurons = pd.DataFrame(neuron_rows)
    predictions = pd.DataFrame(merge_predictions)
    merges = []
    for (target, first, second), group in predictions.groupby(['target', 'first', 'second']):
        baseline = score(group.observed, group.original, False)
        result = score(group.observed, group.merged, False)
        fold_drops = [score(g.observed, g.original, False) - score(g.observed, g.merged, False)
                      for _, g in group.groupby('fold')]
        merges.append(dict(target=target, first=first, second=second, original_accuracy=baseline,
            merged_accuracy=result, accuracy_drop=baseline - result, positive_folds=sum(d > 0 for d in fold_drops)))
    coefficients = pd.DataFrame(coefficient_rows)
    preferences = coefficients.groupby(['target', 'unit_id', 'family']).agg(
        coefficient=('coefficient', 'mean'), positive_folds=('coefficient', lambda x: int((x > 0).sum())),
        training_fraction=('training_fraction', 'mean')).reset_index()
    states = pd.concat(state_rows, ignore_index=True)
    associations = []
    targets_by_id = pd.DataFrame({key: targets[key] for key in cfg.targets}, index=ids)
    for (unit_id, family), group in states.groupby(['unit_id', 'family']):
        labels = targets_by_id.loc[group.trial_id]
        associations.append(dict(unit_id=unit_id, family=family, trials=len(group),
            right_fraction=labels.choice.mean(), reward_fraction=labels.outcome.mean()))
    for name, table in [('neuron_importance', neurons), ('neuron_importance_by_fold', folds),
                        ('family_pair_merging', pd.DataFrame(merges)), ('family_pair_predictions', predictions),
                        ('neuron_family_preferences', preferences), ('preferences_by_fold', coefficients),
                        ('heldout_neuron_families', states), ('neuron_family_task_associations', pd.DataFrame(associations))]:
        table.to_csv(output / f'{name}.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.reconstruction.template_decoder_contribution_plots import plot
    plot(cfg, decoding, neurons, preferences, pd.DataFrame(merges))
    for target in cfg.targets:
        print(f'\n{target}: strongest neuron contributions\n' + neurons[neurons.target == target].nlargest(8, 'accuracy_drop').to_string(index=False))
    print('\nFamily-merging effects\n' + pd.DataFrame(merges).sort_values(['target', 'accuracy_drop'], ascending=[True, False]).to_string(index=False))
