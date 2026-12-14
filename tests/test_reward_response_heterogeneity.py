"""Check anatomical side coding and interpretable model contrasts."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.embeddings.cluster_rpe import linear_fit
from src.experiments.tuning.reward_response_heterogeneity import (
    response_design, coefficient_features, split_trials,
)


def test_side_outcome_contrasts_and_hemisphere_reversal():
    rng = np.random.default_rng(5)
    n = 400
    reward = rng.integers(0, 2, n)
    value = rng.uniform(.1, .9, n)
    error = reward-value
    trials = pd.DataFrame(dict(rewarded=reward, animal_response=rng.integers(0, 2, n),
                               positive_rpe=np.maximum(error, 0), negative_rpe_magnitude=np.maximum(-error, 0),
                               goCue_start_time=np.arange(n)*8., outcome_time=np.arange(n)*8.+rng.uniform(.1, 1, n),
                               stored_trial_index=np.arange(n)))
    licks = [np.array([]), np.array([])]
    baseline = rng.uniform(1, 3, n)
    left = response_design(trials, licks, 'Left', [0, 1], baseline)
    right = response_design(trials, licks, 'Right', [0, 1], baseline)
    np.testing.assert_allclose(left[:, [2, 3]], -right[:, [2, 3]])
    np.testing.assert_allclose(left[:, [0, 1, 4, 5]], right[:, [0, 1, 4, 5]])
    coefficient = np.zeros(13)
    coefficient[[0, 1, 2, 3, 4, 5, 12]] = [8, .4, .3, 1, 1.2, -.6, .1]
    response = left@coefficient
    rows = np.arange(n)
    _, fitted = linear_fit(left, response, rows, rows)
    np.testing.assert_allclose(coefficient_features(fitted), [1.2, -.6, 1.3, .8, -.2], atol=1e-10)
    _, fitted_right = linear_fit(right, response, rows, rows)
    np.testing.assert_allclose(coefficient_features(fitted_right), [1.2, -.6, 1.3, -.8, .2], atol=1e-10)
    cfg = OmegaConf.create(dict(split_repeats=5, split_block_trials=20))
    masks = split_trials(trials, cfg, seed=1)
    for mask in masks:
        for block in np.unique(trials.stored_trial_index//20):
            assert len(np.unique(mask[(trials.stored_trial_index//20).eq(block)])) == 1
        for half in [mask, ~mask]:
            assert trials.loc[half].groupby(['animal_response', 'rewarded']).size().min() >= 3


if __name__ == '__main__':
    test_side_outcome_contrasts_and_hemisphere_reversal()
    print('Passed hemisphere reversal, reward/omission side contrasts, RPE contrasts and disjoint block-split support checks.')
