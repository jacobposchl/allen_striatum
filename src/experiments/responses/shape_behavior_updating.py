"""Relate response-shape diversity to reward learning and subsequent choice updating."""
from itertools import product
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import false_discovery_control
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.task import read_trials
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_biology import behavioral_labels
from src.experiments.responses.shape_next_choice import blocked_splits, loss
from src.experiments.responses.shape_next_choice_data import prepare_recording
from src.experiments.responses.shape_updating_behavior import evaluate_fold, block_interval, reward_contrast
from src.experiments.responses.shape_updating_neural import crossvalidated_shapes, associations


def behavior_summary(predictions, chosen, cfg, rng):
    table = predictions.groupby('index').mean(numeric_only=True).sort_index()
    rows = chosen.source_trial_row.to_numpy()
    result = {}
    for name in ['reward_history', 'value_model']:
        gain = table.choice_history_loss - table[f'{name}_loss']
        estimate, low, high = block_interval(gain.to_numpy(), rows, cfg, rng)
        result.update({f'{name}_gain': estimate, f'{name}_gain_low': low, f'{name}_gain_high': high})
    gain = table.reward_history_loss - table.value_model_loss
    estimate, low, high = block_interval(gain.to_numpy(), rows, cfg, rng)
    result.update(value_vs_history_gain=estimate, value_vs_history_low=low, value_vs_history_high=high)
    contrast, low, high = block_interval(table.reward_stay_contrast.to_numpy(), rows, cfg, rng)
    result.update(reward_stay_contrast=contrast, reward_stay_low=low, reward_stay_high=high)
    result['reward_history_supported'] = result['reward_history_gain_low'] > 0
    result['value_supported'] = result['value_model_gain_low'] > 0 and result['value_vs_history_high'] >= 0
    for name in ['choice_history', 'reward_history', 'value_model']:
        result[f'{name}_log_loss'] = table[f'{name}_loss'].mean()
    rewarded = chosen.rewarded.to_numpy() == 1
    stay = 1 - chosen.target_switch.to_numpy()
    result.update(raw_reward_stay=stay[rewarded].mean(), raw_omission_stay=stay[~rewarded].mean())
    table['source_trial_row'] = rows
    table['rewarded'] = chosen.rewarded.to_numpy()
    table['target_switch'] = chosen.target_switch.to_numpy()
    table['current_right'] = chosen.animal_response.to_numpy()
    table['prediction_error'] = table.rewarded - table.expected_value
    return result, table.reset_index()


def population_results(units, records, nulls, cfg):
    summaries = []
    supported = set(records.loc[records.value_supported, 'recording_file'])
    rng = np.random.default_rng(cfg.seed)
    for cohort in ['all_recordings', 'behavior_supported']:
        for association in ['expectation', 'next_switch', 'observed_next_switch']:
            table = units[units.association == association]
            if cohort == 'behavior_supported':
                table = table[table.recording_file.isin(supported)]
            if table.empty:
                continue
            record = table.groupby(['animal', 'recording_file']).agg(
                effect=('partial_r2', 'mean'), cv_gain=('heldout_error_reduction', 'mean'))
            animal = record.groupby('animal').mean()
            animal_nulls = []
            for animal_id in animal.index:
                paths = record.loc[animal_id].index
                animal_nulls.append(np.mean([nulls[path][association] for path in paths], axis=0))
            null = np.mean(animal_nulls, axis=0)
            observed = animal.effect.mean()
            p = (1 + np.sum(null >= observed)) / (len(null) + 1)
            values = animal.cv_gain.to_numpy()
            boot = rng.choice(values, (cfg.bootstrap_repeats, len(values)), replace=True).mean(axis=1)
            signs = np.array(list(product([-1, 1], repeat=len(values))))
            cv_p = np.mean(np.abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12)
            summaries.append(dict(cohort=cohort, association=association, animals=len(animal),
                recordings=len(record), units=len(table), partial_r2=observed, null_partial_r2=null.mean(),
                conditional_block_sign_p=p, heldout_error_reduction=values.mean(),
                cv_animal_ci_low=np.quantile(boot, .025), cv_animal_ci_high=np.quantile(boot, .975),
                cv_animal_sign_p=cv_p))
    result = pd.DataFrame(summaries)
    result['conditional_q'] = false_discovery_control(result.conditional_block_sign_p)
    return result


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    filters = load_unit_filters()
    if OmegaConf.load(resolve(cfg.cohort_config)).unit_filters != filters:
        raise ValueError('Response-shape cohort does not match current unit filters')
    units = pd.read_csv(resolve(cfg.cohort))
    records, all_predictions, all_parameters, all_trials, all_neural, nulls, curve_rows = [], [], [], [], [], {}, []
    for number, (recording, cohort) in enumerate(units.groupby('recording_file', sort=True)):
        seed = cfg.seed + number
        rng = np.random.default_rng(seed)
        identity = dict(recording_file=recording, animal=int(cohort.animal.iloc[0]))
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            chosen, behavior, activity, shapes, perf, audit = prepare_recording(rec, cohort, cfg, rng)
            trials = behavioral_labels(read_trials(rec, 0)).reset_index(drop=True)
        rows, target = chosen.source_trial_row.to_numpy(int), chosen.target_right.to_numpy(int)
        predictions, parameters = [], []
        cv_errors = np.zeros((len(chosen), len(cohort), 4))
        seen = np.zeros(len(chosen), int)
        print(f'{recording}: {len(chosen)} transitions; reward-learning validation.', flush=True)
        for repeat in range(cfg.cv_repeats):
            for fold, (train, test) in enumerate(blocked_splits(rows, cfg.outer_folds, cfg.cv_block_trials,
                    cfg.value_history_trials + 1, rng)):
                if len(train) < 35:
                    raise ValueError(f'Insufficient purged training trials: {recording}, {len(train)}')
                probability, expected, contrast, fitted, successes = evaluate_fold(
                    trials, chosen, behavior, train, test, cfg, rng)
                errors = crossvalidated_shapes(behavior.to_numpy(), activity, shapes,
                    chosen.rewarded.to_numpy(), chosen.target_switch.to_numpy(), expected, train, test, cfg)
                cv_errors[test] += errors
                seen[test] += 1
                params = dict(**identity, repeat=repeat, fold=fold, train_trials=len(train), test_trials=len(test),
                              alpha_reward=fitted[0], alpha_omission=fitted[1], unchosen_retention=fitted[2],
                              inverse_temperature=fitted[3], successful_starts=successes)
                params.update({f'choice_coefficient_{i}': value for i, value in enumerate(fitted[4:])})
                parameters.append(params)
                for j, index in enumerate(test):
                    record = dict(index=int(index), source_trial_row=int(rows[index]), repeat=repeat, fold=fold,
                                  target_right=int(target[index]), expected_value=expected[index],
                                  reward_stay_contrast=contrast[j])
                    for name, p in probability.items():
                        record[name] = p[j]
                        record[f'{name}_loss'] = loss(target[test], p)[j]
                    predictions.append(record)
        np.testing.assert_array_equal(seen, np.full(len(seen), cfg.cv_repeats))
        cv_errors /= seen[:, None, None]
        prediction = pd.DataFrame(predictions)
        summary, trial = behavior_summary(prediction, chosen, cfg, rng)
        summary.update(reward_contrast(behavior, chosen, cfg))
        print(f'  Reward-history gain {summary["reward_history_gain"]:.4f}; value gain '
              f'{summary["value_model_gain"]:.4f}; supported={summary["value_supported"]}.', flush=True)
        record = dict(**identity, **perf, **audit, **summary)
        records.append(record)
        pd.DataFrame(records).to_csv(output / 'behavior_recordings.csv', index=False)
        all_predictions.append(prediction.assign(**identity))
        all_parameters.extend(parameters)
        all_trials.append(trial.assign(**identity))
        print('  Testing conditional neural shapes and held-out explanatory gains.', flush=True)
        neural, nulls[recording], residuals = associations(behavior.to_numpy(), activity, shapes,
            chosen, trial.expected_value.to_numpy(), cohort, cv_errors, cfg, seed)
        all_neural.append(neural)
        # Save residual curves for the strongest unit per question/recording, irrespective of significance.
        from scipy.fft import idct
        for name in ['expectation', 'next_switch', 'observed_next_switch']:
            best = neural[neural.association == name].sort_values('block_sign_p').iloc[0]
            unit_index = int(best.unit_index)
            residual = residuals[(unit_index, name)]
            value = trial.expected_value.to_numpy()
            for reward in [0, 1]:
                mask = chosen.rewarded.to_numpy() == reward
                low, high = np.quantile(value[mask], [.33, .67])
                for group, take in [('Low value', mask & (value <= low)), ('High value', mask & (value >= high))]:
                    for switch in [0, 1]:
                        selected = take & (chosen.target_switch.to_numpy() == switch)
                        if selected.sum() < 5:
                            continue
                        coefficients = np.zeros(round(np.diff(cfg.window_s).item() / cfg.bin_size_s))
                        coefficients[1:cfg.temporal_coefficients + 1] = residual[selected].mean(axis=0)
                        curve = idct(coefficients, type=2, norm='ortho')
                        curve_rows.extend(dict(**identity, unit_index=unit_index, association=name,
                            reward=reward, value_group=group, switch=switch, trials=int(selected.sum()),
                            time_s=cfg.window_s[0] + (i + .5) * cfg.bin_size_s, residual_shape=value)
                            for i, value in enumerate(curve))
        pd.concat(all_neural).to_csv(output / 'unit_associations.csv', index=False)
        pd.concat(all_predictions).to_csv(output / 'heldout_behavior_predictions.csv', index=False)
        pd.DataFrame(all_parameters).to_csv(output / 'value_parameters.csv', index=False)
    records, neural, trial = pd.DataFrame(records), pd.concat(all_neural), pd.concat(all_trials)
    neural['q'] = false_discovery_control(neural.block_sign_p)
    neural = neural.merge(records[['recording_file', 'value_supported']], on='recording_file', validate='many_to_one')
    neural.to_csv(output / 'unit_associations.csv', index=False)
    trial.to_csv(output / 'trial_values_and_updates.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(output / 'example_residual_curves.csv', index=False)
    population = population_results(neural, records, nulls, cfg)
    population.to_csv(output / 'population_results.csv', index=False)
    animal = records.groupby('animal').agg(recordings=('recording_file', 'size'),
        reward_history_gain=('reward_history_gain', 'mean'), value_model_gain=('value_model_gain', 'mean'),
        reward_stay_contrast=('reward_stay_contrast', 'mean'),
        supported_value_recordings=('value_supported', 'sum'), reward_vs_random_ratio=('reward_vs_random_ratio', 'mean'))
    animal.to_csv(output / 'animal_behavior.csv')
    cfg.unit_filters = filters
    cfg.resolved = dict(value_model='Asymmetric reward/omission Q learning, unchosen decay, softmax plus six choice-history and two time terms; twenty-trial finite history initialized at 0.5',
        source='Model family: https://github.com/AllenNeuralDynamics/aind-dynamic-foraging-models ; local implementation with finite history for strict fold isolation',
        validation='Three repeats of five rotating within-recording 40-trial-block folds; 21-row guard; fixed regularization; all models refit per training fold',
        value_support='Held-out value-model log-loss gain over choice-history baseline has a positive block-bootstrap lower bound; its upper bound relative to reward-history baseline is nonnegative. Predictive support is not latent-value ground truth.',
        shape_tests='Expectation: value and reward x value. Subsequent choice: switch, reward x switch, value x switch, reward x value x switch. Model-free fallback: switch and reward x switch without Q terms. Conditional association, not prospective prediction or mediation.',
        neural_controls='All analysis-1 behavior/history/lick covariates, own rate and temporal amplitude, local 20-trial block intercepts for score tests; next-switch test additionally controls value/outcome terms',
        significance='Shared 20-trial block wild-sign score null within recording; BH over all three tests and all units. Population null conditional on these recorded animals; unit error-reduction estimates use held-out shapes and training-fold behavioral values. Adjusted reward/stay contrast uses full-data penalized logistic fit with block sandwich covariance and t interval; held-out behavior gains use paired block-bootstrap losses.',
        performance='Reward collection reference preserves recorded schedule and response opportunities; no animals excluded for poor performance',
        expectation='Pre-outcome chosen Q value; programmed probabilities are nuisance controls, not subjective expectations')
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.responses.shape_updating_plot import plot_results
    plot_results(records, neural, trial, population, pd.DataFrame(curve_rows), cfg, output)
    print(animal.to_string(), flush=True)
    print(population.to_string(index=False), flush=True)
