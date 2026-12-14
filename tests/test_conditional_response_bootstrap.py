import unittest

import numpy as np

from src.experiments.reconstruction.conditional_group_bootstrap import (
    context_overlap, identify_families, match_templates, propagate_memberships, resample_blocks,
)


class ConditionalResponseBootstrapTests(unittest.TestCase):
    def test_blocks_are_resampled_whole_with_multiplicity(self):
        blocks = np.repeat(np.arange(4), [2, 3, 4, 5])
        indices, drawn = resample_blocks(blocks, np.random.default_rng(42))
        for block in np.unique(blocks):
            counts = np.bincount(indices, minlength=len(blocks))[blocks == block]
            np.testing.assert_array_equal(counts, np.full(len(counts), (drawn == block).sum()))

    def test_label_permutations_are_recovered(self):
        reference = np.array([0, 0, 1, 1, 2, 2])
        candidate = np.array([2, 2, 0, 0, 1, 1])
        mapping, table, jaccard = context_overlap(reference, candidate, 3)
        np.testing.assert_array_equal(mapping[candidate], reference)
        np.testing.assert_allclose(jaccard, 1)
        templates = np.array([[0., 1.], [2., 3.], [4., 5.]])
        mapping, matched, distance = match_templates(templates, templates[[1, 2, 0]])
        np.testing.assert_array_equal(matched, templates)
        np.testing.assert_array_equal(mapping, [1, 2, 0])
        np.testing.assert_allclose(distance, 0)

    def test_membership_propagation_retains_context_splits(self):
        table = np.array([[3, 1], [0, 4]])
        memberships = np.array([[0, 1], [1, 1]])
        probabilities = propagate_memberships(table, memberships, 2)
        np.testing.assert_allclose(probabilities[0], [[.75, .25], [0, 1]])
        np.testing.assert_allclose(probabilities[1], [[0, 1], [0, 1]])
        np.testing.assert_allclose(probabilities.sum(-1), 1)

    def test_poor_templates_are_not_given_zero_displacement_by_matching(self):
        reference = np.array([[0., 1.], [1., 0.]])
        _, _, distance = match_templates(reference, reference + 100)
        self.assertTrue((distance > 100).all())

    def test_family_mapping_allows_splits_and_missing_templates(self):
        reference = np.array([[0., 0.], [1., 0.], [5., 0.]])
        candidate = np.array([[0., .1], [.1, 0.], [5.1, 0.]])
        mapping, representatives, displacement = identify_families(reference, candidate)
        np.testing.assert_array_equal(mapping, [0, 0, 2])
        self.assertTrue(np.isnan(representatives[1]).all())
        self.assertTrue(np.isinf(displacement[1]))
        np.testing.assert_allclose(displacement[[0, 2]], [.1, .1])


if __name__ == '__main__':
    unittest.main()
