"""Checks for shape invariance, independent references, and temporal support."""
import numpy as np

from src.experiments.tuning.bout_response_shape_drift import (
    shape_distance, compare_groups, temporal_groups,
)


def test_shape_distance_ignores_positive_gain_and_offset():
    curve = np.array([[0., 1., 3., 1., 0.]])
    np.testing.assert_allclose(shape_distance(curve, 4 * curve + 7), 0, atol=1e-12)
    np.testing.assert_allclose(shape_distance(curve, 7 - curve), 2, atol=1e-12)
    assert np.isnan(shape_distance(curve, np.ones_like(curve))).all()


def test_overlapping_reference_compares_independent_trials():
    # A self-comparison of the full average would be zero. Independent splits
    # disagree maximally here, and that difference must remain visible.
    curves = np.array([[[0., 1., 0.]], [[1., 0., 1.]],
                       [[0., 1., 0.]], [[1., 0., 1.]]])
    group = np.arange(4)
    change, local = compare_groups(curves, group, group)
    np.testing.assert_allclose(change, 2)
    np.testing.assert_allclose(local, 2)


def test_new_response_shape_is_detected_in_later_trials():
    early = np.array([0., 1., 3., 1., 0.])
    later = early[::-1].copy()
    later = np.roll(later, 2)
    curves = np.stack([early] * 4 + [later] * 4)[:, None, :]
    distance, local = compare_groups(curves, np.arange(4), np.arange(4, 8))
    assert distance[0] > 1
    np.testing.assert_allclose(local, 0, atol=1e-12)


def test_empty_periods_are_not_interpolated():
    times = np.array([0., 1., 2., 3., 100., 101., 102., 103.])
    reference, groups = temporal_groups(times, np.array([1.5, 50., 101.5]), 4, 10.)
    np.testing.assert_array_equal(reference, np.arange(4))
    np.testing.assert_array_equal(groups[0], np.arange(4))
    assert groups[1] is None
    np.testing.assert_array_equal(groups[2], np.arange(4, 8))
