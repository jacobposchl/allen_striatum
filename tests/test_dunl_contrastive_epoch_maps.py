"""Checks for meaningful cross-checkpoint neuron comparisons."""
import numpy as np
from scipy.spatial.distance import pdist

from src.experiments.responses.dunl_contrastive_epoch_maps import (
    align_coordinates, match_cluster_colors, neighbor_retention)


def test_rigid_alignment_preserves_distances_and_recovers_orientation():
    rng = np.random.default_rng(12)
    points = rng.normal(size=(40, 2))
    transform = np.array([[0., 1.], [1., 0.]])
    target = points @ transform+np.array([3., -2.])
    aligned, rotation, translation = align_coordinates(points, target)
    np.testing.assert_allclose(aligned, target, atol=1e-12)
    np.testing.assert_allclose(pdist(aligned), pdist(points), atol=1e-12)
    np.testing.assert_allclose(points @ rotation+translation, aligned, atol=1e-12)


def test_color_matching_handles_permutations_and_extra_communities():
    reference = np.array([0, 0, 0, 1, 1, 1])
    matched, _ = match_cluster_colors(np.array([4, 4, 4, 2, 2, 2]), reference)
    np.testing.assert_array_equal(matched, reference)
    labels = np.array([4, 4, 7, 2, 2, 2])
    matched, mapping = match_cluster_colors(labels, reference)
    assert mapping[4] == 0 and mapping[2] == 1 and mapping[7] == 2
    assert len(np.unique(matched)) == len(np.unique(labels))


def test_neighbor_overlap_ignores_neighbor_rank():
    first = np.array([[1, 2], [0, 2], [0, 1]])
    np.testing.assert_allclose(neighbor_retention(first, first[:, ::-1]), 1)
    changed = np.array([[1, 3], [0, 3], [3, 4]])
    np.testing.assert_allclose(neighbor_retention(first, changed), [.5, .5, 0])
