"""Checks for peak location, ambiguity, and shifting event-relative responses."""
import numpy as np
from src.experiments.tuning.bout_event_peak_timing import peak_timing, timing_variance_order


def test_peak_timing_and_undefined_profiles():
    offsets = np.array([-.4, -.2, 0., .2, .4])
    curves = np.array([[0, 0, 1, 4, 1], [0, 3, 3, 0, 0], [2, 2, 2, 2, 2],
                       [4, 0, 0, 0, 4], [4, 2, 1, 0, 0], [0, 0, 0, 0, 0]])
    latency, boundary = peak_timing(curves, offsets)
    np.testing.assert_allclose(latency, [.2, -.1, np.nan, np.nan, -.4, np.nan])
    np.testing.assert_array_equal(boundary, [False, False, False, False, True, False])


def test_rolling_average_detects_after_to_before_shift():
    offsets = np.arange(-.45, .5, .1)
    peak = np.linspace(.3, -.3, 80)
    curves = np.exp(-.5 * ((offsets[None] - peak[:, None]) / .08) ** 2)
    local = np.stack([curves[max(0,i-10):min(len(curves),i+10)].mean(axis=0) for i in range(len(curves))])
    latency, boundary = peak_timing(local, offsets)
    assert latency[0] > 0 and latency[-1] < 0
    assert np.all(np.diff(latency) <= 1e-10)
    assert not boundary.any()


def test_variance_order_ignores_condition_means_and_missing_windows():
    values = np.full((2, 4, 4, 2), np.nan)
    values[0, 0] = -.4
    values[1, 0] = .4
    values[:, 1, :, :] = np.array([-.4, .4, -.4, .4])[None, :, None]
    values[:, 2, :2, :] = np.array([-.2, .2])[None, :, None]
    values[:, 3, 0, :] = .45
    order, score, _, count = timing_variance_order(values)
    np.testing.assert_array_equal(order, [1, 2, 0, 3])
    np.testing.assert_allclose(score, [0, .16, .04, np.nan])
    assert (count[:, 2] == 2).all()


if __name__ == '__main__':
    test_peak_timing_and_undefined_profiles()
    test_rolling_average_detects_after_to_before_shift()
    test_variance_order_ignores_condition_means_and_missing_windows()
    print('All peak-timing tests passed.')
