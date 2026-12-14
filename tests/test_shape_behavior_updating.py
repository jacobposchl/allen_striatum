import numpy as np
from src.experiments.responses.shape_updating_behavior import value_features, fit_logistic, reward_contrast
from src.experiments.responses.shape_updating_neural import score_test
from src.experiments.responses.shape_next_choice import blocked_splits


def test_expected_value_precedes_current_outcome():
    choices = np.array([0., 1., 0., 0.])
    rewards = np.array([1., 0., 0., 1.])
    usable = np.ones(4, dtype=bool)
    params = np.array([.5, .25, .8])
    a = value_features(params, choices, rewards, usable, np.array([2]), 20, .5)
    rewards[2] = 1
    b = value_features(params, choices, rewards, usable, np.array([2]), 20, .5)
    assert a[0, 0] == b[0, 0]
    assert a[0, 1] != b[0, 1]
    np.testing.assert_allclose(a[0, 0], .6)


def test_value_history_and_future_targets_are_isolated():
    rows = np.arange(500)
    for train, test in blocked_splits(rows, 5, 40, 21, np.random.default_rng(4)):
        a = set((rows[train, None] + np.arange(-20, 2)).ravel())
        b = set((rows[test, None] + np.arange(-20, 2)).ravel())
        assert not a.intersection(b)


def test_score_test_controls_a_shared_covariate_and_detects_unique_shape():
    rng = np.random.default_rng(5)
    nuisance = rng.normal(size=(400, 1))
    target = nuisance + rng.normal(size=(400, 1))
    blocks = np.arange(400) // 20
    signs = rng.choice([-1, 1], (2000, 20))
    response = nuisance @ np.array([[1., 2.]])
    r2, _, p, _ = score_test(response, nuisance, target, blocks, signs)
    assert r2 == 0 and p == 1
    response += target @ np.array([[.8, -.4]]) + rng.normal(0, .1, (400, 2))
    r2, _, p, _ = score_test(response, nuisance, target, blocks, signs)
    assert r2 > .9 and p < .005


def test_behavior_fit_detects_reward_stay_without_neural_data():
    rng = np.random.default_rng(19)
    reward = rng.integers(2, size=1000)
    stay = rng.random(1000) < np.where(reward, .8, .3)
    weights = fit_logistic(np.c_[np.ones(1000), reward], stay.astype(float), 1.)
    assert weights[1] > 1.5


def test_block_robust_reward_contrast_recovers_known_difference():
    import pandas as pd
    from omegaconf import OmegaConf
    rng = np.random.default_rng(6)
    n = 500
    side, reward = rng.integers(2, size=n), rng.integers(2, size=n)
    features = {}
    for lag in range(6):
        s, r = np.roll(side, lag) * 2 - 1, np.roll(reward, lag)
        features[f'choice_lag{lag}'] = s
        features[f'reward_lag{lag}'] = r
        features[f'choice_reward_lag{lag}'] = s * r
    features['progress'] = np.arange(n) / n
    features['progress_squared'] = features['progress'] ** 2
    stay = rng.random(n) < np.where(reward, .8, .35)
    chosen = pd.DataFrame(dict(source_trial_row=np.arange(n), animal_response=side,
                              target_right=np.where(stay, side, 1 - side)))
    result = reward_contrast(pd.DataFrame(features), chosen,
                            OmegaConf.create(dict(behavior_l2=1., inference_block_trials=20)))
    assert result['reward_stay_low'] > 0
    assert .3 < result['reward_stay_contrast'] < .6
