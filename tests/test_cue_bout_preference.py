"""Check pooled rates, preference shifts, silence, and outcome separation."""
import numpy as np

from src.experiments.tuning.cue_bout_preference import interval_counts, pooled_rate_difference, row_zscore


def test_exact_interval_counts():
    spikes = [0, .02, .049, .05, .07, .1, .2]
    counts = interval_counts(spikes, [[0, .05, .1], [.02, .02, .07], [0, .05, .05]])
    np.testing.assert_array_equal(counts, [[3, 2], [0, 3], [3, 0]])


def test_preference_shift_and_outcome_separation():
    outcomes = np.tile(['reward', 'omission'], 9)
    before = np.full((18, 1), 5.)
    during = np.ones_like(before)
    during[::2, 0] = np.arange(1, 10)
    difference, _, _ = pooled_rate_difference(before, during, np.ones((18, 2)), outcomes, 5)
    np.testing.assert_allclose(difference[[4, 6, 8, 10, 12], 0], [-2, -1, 0, 1, 2])
    np.testing.assert_allclose(difference[[5, 7, 9, 11, 13], 0], -4)
    assert np.isnan(difference[:4]).all() and np.isnan(difference[-4:]).all()


def test_silence_and_zero_bout_spikes_are_defined():
    outcomes = np.repeat(['reward', 'omission'], 5)
    before = np.zeros((10, 3))
    during = np.zeros_like(before)
    before[:, 0] = 2
    during[:, 2] = 3
    difference, _, _ = pooled_rate_difference(before, during, np.ones((10, 2)), outcomes, 5)
    np.testing.assert_allclose(difference[[2, 7]], [[-2, 0, 3], [-2, 0, 3]])


def test_pool_counts_and_durations_before_subtracting():
    outcomes = np.tile(['reward', 'omission'], 5)
    before = np.ones((10, 1))
    during = np.full_like(before, 2)
    durations = np.ones((10, 2))
    before[::2, 0] = [1, 2, 3, 4, 20]
    durations[8, 0] = 6
    durations[1::2, 1] = 4
    difference, pre_rate, bout_rate = pooled_rate_difference(before, during, durations, outcomes, 5)
    # Reward: 10/5 - 30/10 = -1 Hz; omission: 10/20 - 5/5 = -0.5 Hz.
    np.testing.assert_allclose(pre_rate[[4, 5], 0], [3, 1])
    np.testing.assert_allclose(bout_rate[[4, 5], 0], [2, .5])
    np.testing.assert_allclose(difference[[4, 5], 0], [-1, -.5])


def test_missing_counts_propagate_without_skipping_trials():
    outcomes = np.tile(['reward', 'omission'], 9)
    before = np.ones((18, 1))
    during = np.full_like(before, 2)
    before[8] = np.nan
    difference, _, _ = pooled_rate_difference(before, during, np.ones((18, 2)), outcomes, 5)
    assert np.isnan(difference[[4, 6, 8, 10, 12]]).all()
    np.testing.assert_allclose(difference[[5, 7, 9, 11, 13]], 1)


def test_zero_and_missing_durations():
    outcomes = np.repeat(['reward', 'omission'], 5)
    counts = np.ones((10, 1))
    for column in [0, 1]:
        durations = np.ones((10, 2))
        durations[:5, column] = 0
        durations[5, column] = np.nan
        assert np.isnan(pooled_rate_difference(counts, counts, durations, outcomes, 5)[0]).all()
    # A single zero-length bout contributes zero spikes and zero exposure.
    during = counts.copy()
    during[0] = 0
    durations = np.ones((10, 2))
    durations[0, 1] = 0
    difference, _, _ = pooled_rate_difference(counts, during, durations, outcomes, 5)
    np.testing.assert_allclose(difference[[2, 7], 0], 0)


def test_shared_row_zscore_preserves_outcome_offsets_and_missing_windows():
    # First two windows represent reward; last two represent omission.
    values = np.array([[0., 3., np.nan], [2., 3., np.nan],
                       [4., 3., np.nan], [6., 3., np.nan], [np.nan, np.nan, np.nan]])
    scores, means, scales = row_zscore(values)
    np.testing.assert_allclose(means[:2], [3, 3])
    np.testing.assert_allclose(scales[:2], [np.sqrt(5), 0])
    np.testing.assert_allclose(scores[:4, 0], [-3/np.sqrt(5), -1/np.sqrt(5),
                                               1/np.sqrt(5), 3/np.sqrt(5)])
    assert scores[:2, 0].mean() < 0 and scores[2:4, 0].mean() > 0
    np.testing.assert_allclose(scores[:4, 1], 0)
    assert np.isnan(scores[4]).all() and np.isnan(scores[:, 2]).all()
    assert np.isnan(means[2]) and np.isnan(scales[2])


if __name__ == '__main__':
    test_exact_interval_counts()
    test_preference_shift_and_outcome_separation()
    test_silence_and_zero_bout_spikes_are_defined()
    test_pool_counts_and_durations_before_subtracting()
    test_missing_counts_propagate_without_skipping_trials()
    test_zero_and_missing_durations()
    test_shared_row_zscore_preserves_outcome_offsets_and_missing_windows()
    print('Cue/bout firing-preference checks passed.')
