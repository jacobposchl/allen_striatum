"""Check causal expectations and distinguish outcome-only from genuine RPE effects."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.tuning.reward_expectation import q_learning_trajectory
from src.embeddings.cluster_rpe import score_neuron


def test_value_updates_and_no_current_outcome_leakage():
    parameters = np.array([.5, .2, .8, 2., 0.])
    choices = np.array([0, 1, 0, 0])
    rewards = np.array([1., 1., 0., 1.])
    trajectory = q_learning_trajectory(parameters, choices, rewards)
    np.testing.assert_allclose(trajectory[:, :2], [[0, 0], [.5, 0], [.4, .5], [.32, .4]])
    np.testing.assert_allclose(trajectory[:, 3], [1, 1, -.4, .68])
    changed = rewards.copy()
    changed[2:] = 1-changed[2:]
    other = q_learning_trajectory(parameters, choices, changed)
    np.testing.assert_allclose(trajectory[:3, :3], other[:3, :3])


def test_outcome_confound_and_separate_error_signs():
    rng = np.random.default_rng(12)
    n = 600
    value = rng.uniform(.05, .95, n)
    reward = (rng.random(n) < value).astype(float)
    error = reward-value
    positive, negative = np.maximum(error, 0), np.maximum(-error, 0)
    common = np.column_stack([np.ones(n), reward])
    designs = dict(outcome=common, signed=np.column_stack([common, error]),
                   split=np.column_stack([common, positive, negative]))
    baseline = rng.uniform(0, 2, n)
    trials = pd.DataFrame(dict(rewarded=reward, stored_trial_index=np.arange(n)))
    cfg = OmegaConf.create(dict(neural_folds=5, fold_gap_trials=5))
    outcome_only = 10+3*reward+.2*baseline
    scores, predictions = score_neuron(designs, baseline, outcome_only, trials, cfg)
    assert np.corrcoef(error, outcome_only)[0, 1] > .5  # A naive RPE slope is confounded.
    np.testing.assert_allclose([scores['positive_rpe_slope_hz'], scores['negative_rpe_magnitude_slope_hz']], 0, atol=1e-10)
    np.testing.assert_allclose(predictions, np.tile(outcome_only[:, None], (1, 3)), atol=1e-10)
    response = outcome_only+2*positive-1.5*negative
    scores, _ = score_neuron(designs, baseline, response, trials, cfg)
    np.testing.assert_allclose([scores['positive_rpe_slope_hz'], scores['negative_rpe_magnitude_slope_hz']], [2, -1.5], atol=1e-10)
    assert scores['split_cv_r2'] > .999999
    assert scores['split_cv_r2'] > scores['outcome_cv_r2']


if __name__ == '__main__':
    test_value_updates_and_no_current_outcome_leakage()
    test_outcome_confound_and_separate_error_signs()
    print('Passed causal value updates, outcome confounding, separate RPE signs and held-out prediction checks.')
