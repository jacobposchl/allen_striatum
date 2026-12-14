"""Numerical checks for the scientific trial-cloud comparison."""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

from src.experiments.reconstruction.cloud_transport import condition_distances


def settings():
    return SimpleNamespace(device='cpu', transport=SimpleNamespace(batch_size=8))


def test_transport_detects_different_clouds_with_identical_centroids():
    clouds = np.array([[[-1., 0.], [1., 0.]], [[-2., 0.], [2., 0.]]])
    centroid, transport = condition_distances(clouds, 'euclidean', settings())
    np.testing.assert_allclose(centroid, 0)
    np.testing.assert_allclose(transport, [[0, 1], [1, 0]])


def test_transport_matches_independent_linear_program_and_ignores_trial_order():
    rng = np.random.default_rng(7)
    clouds = rng.normal(size=(2, 4, 3))
    _, transport = condition_distances(clouds, 'euclidean', settings())
    cost = ((clouds[0, :, None] - clouds[1, None]) ** 2).sum(-1)
    n = len(cost)
    constraints = np.concatenate([np.kron(np.eye(n), np.ones((1, n))),
                                  np.kron(np.ones((1, n)), np.eye(n))], axis=0)
    fit = linprog(cost.ravel(), A_eq=constraints, b_eq=np.full(2 * n, 1 / n), bounds=(0, None))
    assert fit.success
    np.testing.assert_allclose(transport[0, 1], fit.fun, atol=1e-10)
    clouds[1] = clouds[1, ::-1]
    _, reordered = condition_distances(clouds, 'euclidean', settings())
    np.testing.assert_allclose(transport, reordered, atol=1e-10)


def test_cosine_transport_is_invariant_to_positive_point_scaling():
    rng = np.random.default_rng(5)
    clouds = rng.normal(size=(2, 4, 3))
    centroid, transport = condition_distances(clouds, 'cosine', settings())
    scaled_centroid, scaled = condition_distances(clouds * rng.uniform(.1, 5, (2, 4, 1)), 'cosine', settings())
    np.testing.assert_allclose(transport, scaled, atol=1e-10)
    np.testing.assert_allclose(centroid, scaled_centroid, atol=1e-10)
