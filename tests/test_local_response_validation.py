import unittest

import numpy as np

from src.experiments.reconstruction.local_response_validation import (
    distribution_overlap, match_local_trials, response_frequencies,
)


class LocalResponseValidationTests(unittest.TestCase):
    def test_trial_pairs_are_disjoint_and_use_all_but_an_odd_trial(self):
        pairs = match_local_trials([0, .1, 3, 3.1, 7], [.3, .31, 1., 1.01, .8], 2, .5)
        self.assertEqual(pairs.shape, (2, 2))
        self.assertEqual(len(np.unique(pairs)), 4)
        self.assertEqual({frozenset(p) for p in pairs}, {frozenset([0, 1]), frozenset([2, 3])})

    def test_changing_trial_labels_can_have_perfect_distribution_reliability(self):
        first = response_frequencies(np.array([[0], [1], [0], [1]]), 3)
        second = response_frequencies(np.array([[1], [0], [1], [0]]), 3)
        np.testing.assert_allclose(first, [[.5, .5, 0.]])
        np.testing.assert_allclose(distribution_overlap(first, second), 1.)

    def test_distinct_local_distributions_have_zero_overlap(self):
        np.testing.assert_allclose(distribution_overlap(np.array([[1., 0.]]), np.array([[0., 1.]])), 0.)

    def test_absent_response_family_is_allowed(self):
        frequencies = response_frequencies(np.zeros((8, 2), dtype=int), 6)
        np.testing.assert_array_equal(frequencies[:, 1:], 0)
        np.testing.assert_allclose(frequencies.sum(-1), 1)


if __name__ == '__main__':
    unittest.main()
