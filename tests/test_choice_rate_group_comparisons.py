import unittest

import numpy as np
import pandas as pd

from src.experiments.tuning.choice_rate_group_comparisons import (
    animal_distributions, animal_sign_flip, bootstrap_mouse_weights, holm_adjust, matched_samples,
)


class ChoiceRateGroupComparisonTests(unittest.TestCase):
    def test_matching_keeps_only_sessions_with_both_groups(self):
        data = pd.DataFrame(dict(animal=[1, 1, 1, 2, 2], recording=['a', 'a', 'b', 'c', 'c'],
                                 label=['D1', 'D2', 'D1', 'D1', 'D2']))
        used, support = matched_samples(data, 'label', 'D1', 'D2', 'recording')
        self.assertEqual(set(used.recording), {'a', 'c'})
        self.assertFalse(support.set_index('recording').loc['b', 'included'])

    def test_hemispheres_are_paired_by_mouse_across_recordings(self):
        data = pd.DataFrame(dict(animal=[1, 1, 2, 2, 3], recording=list('abcde'),
                                 hemisphere=['Left', 'Right', 'Left', 'Right', 'Left']))
        used, _ = matched_samples(data, 'hemisphere', 'Left', 'Right', 'animal')
        self.assertEqual(set(used.animal), {1, 2})
        self.assertEqual(used.recording.nunique(), 4)

    def test_large_recordings_do_not_dominate_mouse_distributions(self):
        data = pd.DataFrame(dict(animal=[1] * 6, recording=['a'] * 4 + ['b'] * 2,
                                 label=['D1', 'D1', 'D1', 'D2', 'D1', 'D2'],
                                 value=[0., 0., 0., 0., 10., 0.]))
        grid, cdfs, means, _ = animal_distributions(data, 'label', 'D1', 'D2', 'value')
        self.assertEqual(means[0, 0], 5.)
        self.assertEqual(cdfs[0, 0, np.flatnonzero(grid == 0.)[0]], .5)
        duplicated = pd.concat([data, data.loc[data.recording.eq('a')]], ignore_index=True)
        grid2, cdfs2, means2, _ = animal_distributions(duplicated, 'label', 'D1', 'D2', 'value')
        np.testing.assert_array_equal(grid, grid2)
        np.testing.assert_allclose(cdfs, cdfs2)
        np.testing.assert_allclose(means, means2)

    def test_sign_flips_preserve_whole_mouse_curves_and_finite_resolution(self):
        contrasts = np.tile([0., .4, -.2, 0.], (4, 1))
        distance, p_value, arrangements = animal_sign_flip(contrasts)
        self.assertEqual(distance, .4)
        self.assertEqual(p_value, .125)
        self.assertEqual(arrangements, 16)
        self.assertEqual(animal_sign_flip(contrasts[:2])[1], .5)
        cancelling = np.array([[0., .4], [0., -.4], [0., .2], [0., -.2]])
        self.assertEqual(animal_sign_flip(cancelling)[1], 1.)
        self.assertEqual(animal_sign_flip(np.zeros((4, 2)))[1], 1.)

    def test_bootstrap_uses_the_same_mouse_draws_for_paired_groups(self):
        weights = bootstrap_mouse_weights(4, 1000, np.random.default_rng(0))
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        first = np.array([1., 20., -5., 8.])
        second = first - 2.
        np.testing.assert_allclose(weights @ first - weights @ second, 2.)

    def test_holm_preserves_original_order_and_bounds(self):
        np.testing.assert_allclose(holm_adjust([.04, .01, .03]), [.06, .03, .06])
        np.testing.assert_allclose(holm_adjust([.125] * 9), np.ones(9))
        with self.assertRaises(ValueError):
            holm_adjust([np.nan])


if __name__ == '__main__':
    unittest.main()
