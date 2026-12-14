"""Check OLS contrasts, temporal validation, and observation windows."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiments.tuning.choice_bout_duration import choice_bouts
from src.experiments.tuning.choice_bout_rate_glm import (
    block_covariance, chronological_folds, fit_model, prepare_trials,
    trial_design, validate_prediction,
)
from src.experiments.tuning.cell_type_firing_distributions import interval_counts


def test_effect_coding_and_hemisphere_preserve_contrast_meaning():
    trials = pd.DataFrame(dict(choice_side=[0, 0, 1, 1], rewarded=[1, 0, 1, 0], cue_s=range(4)))
    left, names = trial_design(trials, 'Left', degree=0)
    right, _ = trial_design(trials, 'Right', degree=0)
    beta = np.array([1., .8, -.4, .6])
    values = left @ beta
    assert names == ['intercept', 'side', 'outcome', 'interaction']
    np.testing.assert_allclose((values[0] + values[1] - values[2] - values[3]) / 2, beta[1])
    np.testing.assert_allclose((values[0] + values[2] - values[1] - values[3]) / 2, beta[2])
    np.testing.assert_allclose(values[0] - values[1] - values[2] + values[3], beta[3])
    np.testing.assert_allclose(right @ (beta * [1, -1, 1, -1]), values)


def test_ols_matches_condition_means_with_unequal_condition_counts():
    condition = np.repeat(np.arange(4), [20, 60, 30, 80])
    trials = pd.DataFrame(dict(choice_side=condition // 2, rewarded=condition % 2,
                               cue_s=np.arange(len(condition))))
    design, _ = trial_design(trials, 'Left')
    rates = np.random.default_rng(42).poisson(np.array([0., 4., 9., 12.])[condition]) / 1.5
    estimate, status = fit_model(rates, design, condition)
    assert status == 'fit'
    for value in range(4):
        np.testing.assert_allclose((design @ estimate)[condition == value], rates[condition == value].mean(), atol=1e-12)
    flipped = design * [1, -1, 1, -1]
    other, _ = fit_model(rates, flipped, condition)
    np.testing.assert_allclose(other, estimate * [1, -1, 1, -1], atol=1e-12)


def test_cluster_covariance_matches_intercept_only_analytic_result():
    counts = np.array([1, 3, 7, 9, 1, 1, 6, 4.])
    expected = np.full(8, counts.mean())
    blocks = np.repeat(np.arange(4), 2)
    covariance = block_covariance(counts, expected, np.ones((8, 1)), blocks)
    grouped_residual = counts.reshape(4, 2).sum(axis=1) - 2 * counts.mean()
    analytic = 4 / 3 * np.sum(grouped_residual**2) / len(counts)**2
    np.testing.assert_allclose(covariance, [[analytic]])


def test_folds_hold_out_each_trial_once_and_guard_neighboring_blocks():
    blocks = np.repeat(np.arange(50), 10)
    covered = np.zeros(len(blocks), int)
    for _, train, test in chronological_folds(blocks, 3, 1):
        assert not np.any(train & test)
        assert np.min(abs(blocks[train, None] - blocks[None, test])) > 1
        covered += test
    np.testing.assert_array_equal(covered, 1)


def test_zero_spikes_are_valid_but_missing_conditions_are_not():
    condition = np.tile(np.arange(4), 20)
    trials = pd.DataFrame(dict(choice_side=condition // 2, rewarded=condition % 2,
                               cue_s=np.arange(len(condition))))
    design, _ = trial_design(trials, 'Left')
    for rates in [np.where(condition == 2, 0., 10.), np.zeros(len(condition))]:
        estimate, status = fit_model(rates, design, condition)
        assert status == 'fit' and np.isfinite(estimate).all()
        np.testing.assert_allclose(design @ estimate, rates, atol=1e-12)
    use = condition != 2
    estimate, status = fit_model(rates[use], design[use], condition[use])
    assert estimate is None and status == 'missing_condition'


def test_crossvalidation_detects_signal_and_uses_training_only_baseline():
    rng = np.random.default_rng(18)
    condition = np.tile(np.arange(4), 125)
    trials = pd.DataFrame(dict(choice_side=condition // 2, rewarded=condition % 2,
                               cue_s=np.arange(len(condition))))
    design, _ = trial_design(trials, 'Left')
    rates = design @ [20, 12., -7., 5.] + rng.normal(size=len(condition))
    folds = list(chronological_folds(np.arange(len(rates)) // 10, 3, 1))
    result, predictions = validate_prediction(rates, design, condition, folds, 5)
    assert all(row['status'] == 'fit' for row in result)
    assert sum(row['test_trials'] for row in result) == len(rates)
    assert sum(row['baseline_sse'] - row['model_sse'] for row in result) > 100
    for row, prediction, (_, train, test) in zip(result, predictions, folds):
        np.testing.assert_allclose(row['baseline_rate_hz'], rates[train].mean())
        np.testing.assert_allclose(prediction['predicted_rate_hz'],
                                   design[test] @ np.linalg.lstsq(design[train], rates[train], rcond=None)[0])
    np.testing.assert_array_equal(np.sort(np.concatenate([p['trial_index'] for p in predictions])),
                                  np.arange(len(rates)))
    changed = rates.copy()
    changed[folds[0][2]] += 100
    new, _ = validate_prediction(changed, design, condition, folds, 5)
    for term in ['intercept', 'side', 'outcome', 'interaction']:
        assert result[0][f'{term}_beta'] == new[0][f'{term}_beta']
    assert result[0]['baseline_rate_hz'] == new[0]['baseline_rate_hz']


def test_time_adjustment_recovers_signal_confounded_with_session_time():
    rng = np.random.default_rng(23)
    n = 600
    side = (rng.random(n) < np.linspace(.1, .9, n)).astype(int)
    reward = rng.integers(0, 2, n)
    trials = pd.DataFrame(dict(choice_side=side, rewarded=reward, cue_s=np.arange(n)))
    design, _ = trial_design(trials, 'Left', degree=3)
    beta = np.array([20., 2., -3., 1., 10., 2., -1.])
    rates = design @ beta
    condition = 2 * side + reward
    adjusted, status = fit_model(rates, design, condition)
    primary, _ = fit_model(rates, design[:, :4], condition)
    assert status == 'fit'
    np.testing.assert_allclose(adjusted, beta, atol=1e-10)
    assert abs(primary[1] - beta[1]) > 2


def test_choice_window_uses_actual_choice_and_keeps_full_duration():
    class Recording:
        info = {'origin_s': 100.}
        def intervals(self, name):
            return np.array([[100., 105.], [107., 112.]])
        def _interval(self, name):
            return np.array([[100., 112.]])
    trials = pd.DataFrame(dict(stored_trial_index=range(6), id=range(6),
                               animal_response=[0, 1, 0, 1, 2, 1], rewarded=[1, 0, 1, 0, 0, 1],
                               goCue_start_time=[.9, 3.5, 7.5, 9.4, 10.8, 11.1],
                               choice_time=[1., 4.5, 8., 10., np.nan, 11.2],
                               usable=[True, True, True, True, True, False],
                               exclusion_reason=['', '', '', '', '', 'ambiguous_reward']))
    cfg = SimpleNamespace(window='choice_lick', window_s=[-.5, 1.],
                          uncertainty=SimpleNamespace(block_trials=10))
    with patch('src.experiments.tuning.choice_bout_rate_glm.audit_trials', return_value=(trials, {})):
        audit, selected = prepare_trials(Recording(), cfg)
    assert audit.status.tolist() == ['included', 'incomplete_neural_window', 'included',
                                     'crosses_next_cue', 'no_response', 'ambiguous_reward']
    assert selected.stored_trial_index.tolist() == [0, 2]
    np.testing.assert_allclose(selected.window_seconds, 1.5)
    np.testing.assert_allclose(selected.window_start_s, [.5, 7.5])
    np.testing.assert_allclose(selected.window_stop_s, [2., 9.])
    windows = selected[['window_start_s', 'window_stop_s']].to_numpy() + 100
    np.testing.assert_array_equal(interval_counts(np.array([100.5, 101., 102., 107.5, 109.]),
                                                 windows), [2, 1])


def test_bout_extraction_can_omit_an_unrelated_fixed_neural_window():
    class Recording:
        info = {'origin_s': 0.}
        def events(self, name):
            return np.array([1., 1.2, 1.4]) if name == 'left_lick' else np.array([])
        def intervals(self, domain):
            return np.array([[0., 5.]])
    trials = pd.DataFrame(dict(stored_trial_index=[0], id=[0], animal_response=[0],
                               rewarded=[1], goCue_start_time=[.9], choice_time=[1.],
                               usable=[True], exclusion_reason=['']))
    with patch('src.experiments.tuning.choice_bout_duration.audit_trials', return_value=(trials, {})):
        result = choice_bouts(Recording(), SimpleNamespace(bout_gap_s=.5))
    assert result.status.tolist() == ['included']
    np.testing.assert_allclose(result.offset_s, [1.4])
    assert 'neural_eligible' not in result


def test_missing_training_condition_skips_fold_and_sparse_support_is_flagged():
    condition = np.r_[np.repeat(3, 40), np.tile([0, 1, 2], 40)]
    trials = pd.DataFrame(dict(choice_side=condition // 2, rewarded=condition % 2,
                               cue_s=np.arange(len(condition))))
    design, _ = trial_design(trials, 'Left')
    rates = design @ [10., 2., 1., .5]
    folds = list(chronological_folds(np.arange(len(rates)) // 10, 3, 1))
    rows, predictions = validate_prediction(rates, design, condition, folds, 5)
    assert rows[0]['status'] == 'missing_condition' and rows[0]['sparse_train']
    assert np.isnan(rows[0]['model_sse'])
    assert len(predictions) == 2
    assert rows[1]['status'] == 'fit' and rows[1]['sparse_test']
