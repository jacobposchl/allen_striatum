"""Numerical contracts for interactive neighbor response comparisons."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.experiments.reconstruction.joint_latent_explorer import (
    nearest, normalize, response_curve)


def test_neighbors_match_brute_force_and_respect_distinct_units():
    rng = np.random.default_rng(34)
    features = normalize(rng.normal(size=(53, 7)))
    features[8] = 0
    eligible = np.arange(53) % 3 != 0
    anchor = 2
    indices, scores = nearest(features, anchor, eligible, 9)
    allowed = np.flatnonzero(eligible & (np.arange(53) != anchor) & (np.arange(53) != 8))
    expected = allowed[np.argsort(-(features[allowed] @ features[anchor]))[:9]]
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_allclose(scores, features[indices] @ features[anchor], atol=1e-6)
    keys = np.array([f'cell{i // 3}' for i in range(53)])
    indices, _ = nearest(features, anchor, eligible, 9, keys)
    assert len(np.unique(keys[indices])) == 9
    for index in indices:
        alternatives = allowed[keys[allowed] == keys[index]]
        assert features[index] @ features[anchor] >= max(features[alternatives] @ features[anchor]) - 1e-6


def test_empty_and_small_pools_do_not_fill_with_invalid_neighbors():
    features = normalize(np.eye(4))
    indices, _ = nearest(features, 0, np.array([True, False, False, False]), 10)
    assert len(indices) == 0
    indices, _ = nearest(features, 0, np.array([True, True, False, False]), 10)
    np.testing.assert_array_equal(indices, [1])
    assert response_curve(np.ones((4, 7)), [], 100, False, .1) is None
    assert response_curve(np.ones((4, 7)), [1, 2], 100, True, .1) is None


def test_average_precedes_normalization_and_smoothing():
    values = np.array([[0, 40, 0, 0, 0], [0, 0, 2, 3, 0]], dtype=float)
    result = response_curve(values, [0, 1], 100, True, .1)
    expected = gaussian_filter1d(values.mean(0), 1, mode='reflect')
    expected = (expected - expected.mean()) / expected.std()
    np.testing.assert_allclose(result, expected)
    wrong = np.mean([response_curve(values, [i], 100, True, .1) for i in range(2)], axis=0)
    assert not np.allclose(result, wrong)
