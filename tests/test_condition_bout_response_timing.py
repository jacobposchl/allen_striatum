"""Baseline-relative suppression, unchanged responses, and untimed flat changes."""
import numpy as np
from src.experiments.tuning.condition_bout_response_timing import baseline_relative_timing, positive_bin_timing


def test_baseline_relative_timing():
    offsets = np.array([-.4, 0, .4, .8, 1.2])
    curves = np.array([[5, 5, 0, 5, 5], [0, 0, 0, 0, 0],
                       [0, 0, 0, 0, 0], [3, 3, 3, 3, 3],
                       [3, 3, 3, 3, 3], [1, 1, 4, 1, 1],
                       [5, 0, 0, 5, 5], [np.nan, 0, 0, 0, 0]])
    baseline = np.array([5, 5, 0, 3, 1, 1, 5, 0])
    latency, amplitude, state = baseline_relative_timing(curves, baseline, offsets)
    np.testing.assert_allclose(latency, [.4, np.nan, np.nan, np.nan, np.nan, .4, .2, np.nan])
    np.testing.assert_allclose(amplitude, [-5, -5, 0, 0, 2, 3, -5, np.nan])
    np.testing.assert_array_equal(state, [1, 3, 2, 2, 3, 1, 1, 0])


def test_positive_bin_timing():
    offsets = np.array([-.25, .25, .75])
    responses = np.array([[0, 6, 4], [0, 0, 0], [3, 3, 3],
                          [2, 5, 5], [np.nan, 1, 2]])
    baseline = np.array([5, 5, 3, 1, 0])
    latency, amplitude, state = positive_bin_timing(responses, baseline, offsets)
    # A deeper suppression must not beat a positive elevation; no elevation is untimed.
    np.testing.assert_allclose(latency, [.25, np.nan, np.nan, .25, np.nan])
    np.testing.assert_allclose(amplitude, [1, 0, 0, 4, np.nan])
    np.testing.assert_array_equal(state, [1, 2, 2, 1, 0])


if __name__ == '__main__':
    test_baseline_relative_timing()
    test_positive_bin_timing()
    print('Baseline-relative timing checks passed.')
