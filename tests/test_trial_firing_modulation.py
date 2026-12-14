"""Check time normalization and trial/ITI boundaries."""
import numpy as np
import pandas as pd

from src.experiments.tuning.trial_firing_modulation import firing_contrast, trial_partition


def test_rates_account_for_unequal_durations_and_half_open_boundaries():
    trials = pd.DataFrame({'cue': [2., 7.], 'end': [4., 9.]})
    inside, outside, seconds = trial_partition(trials, np.array([[0., 10.]]), 'cue', 'end')
    spikes = np.arange(10.)
    counts, rates, score = firing_contrast(spikes, inside, outside, seconds)
    np.testing.assert_array_equal(counts, [4, 6])
    np.testing.assert_allclose(rates, [1, 1])
    assert score == 0
    counts, _, _ = firing_contrast(np.array([2., 4., 7., 9., 10.]), inside, outside, seconds)
    np.testing.assert_array_equal(counts, [2, 2])


def test_scores_and_missing_time():
    trials = pd.DataFrame({'cue': [1., 7.], 'end': [3., 9.]})
    behavior = np.array([[0., 4.], [6., 10.]])
    inside, outside, seconds = trial_partition(trials, behavior, 'cue', 'end')
    np.testing.assert_allclose(seconds, [4., 4.])
    _, _, score = firing_contrast(np.array([1.5, 5.]), inside, outside, seconds)
    assert score == 1
    _, _, score = firing_contrast(np.array([.5, 5.]), inside, outside, seconds)
    assert score == -1
    _, _, score = firing_contrast(np.array([]), inside, outside, seconds)
    assert np.isnan(score)
    _, _, score = firing_contrast(np.array([.5, 1.2, 1.4]), inside, outside, seconds)
    np.testing.assert_allclose(score, 1/3)
