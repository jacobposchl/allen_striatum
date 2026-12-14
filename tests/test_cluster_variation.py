"""Verify that mean-curve differences and changing responses are separated."""
import unittest

import numpy as np

from src.experiments.reconstruction.cluster_variation import variation_components


class ClusterVariationTests(unittest.TestCase):
    def setUp(self):
        self.full = np.array([[[1., 3.]], [[3., 1.]], [[2., 4.]], [[4., 2.]]])

    def test_identical_trial_changes_with_mean_shift(self):
        result = variation_components(self.full, self.full + np.array([[[5., -2.]]]))
        np.testing.assert_allclose(result['retained_variation'], 1)
        np.testing.assert_allclose(result['mean_curve_error'], 14.5)
        np.testing.assert_allclose(result['centered_mismatch'], 0)

    def test_constant_template_loses_all_trial_changes(self):
        compressed = np.broadcast_to(self.full.mean(0), self.full.shape)
        result = variation_components(self.full, compressed)
        np.testing.assert_allclose(result['retained_variation'], 0)
        np.testing.assert_allclose(result['template_variance'], 0)

    def test_decomposition_and_within_condition_changes(self):
        compressed = np.broadcast_to(np.array([[[2., 2.]]]), self.full.shape).copy()
        compressed[2:] += 1
        result = variation_components(self.full, compressed, np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(result['retained_variation'], 0)
        np.testing.assert_allclose(result['total_error'], result['centered_mismatch'] + result['mean_curve_error'])
        self.assertGreater(variation_components(self.full, compressed)['retained_variation'][0], 0)

    def test_shape_metric_ignores_trial_constant_offsets(self):
        compressed = self.full + np.arange(4)[:, None, None]
        result = variation_components(self.full, compressed, shape_only=True)
        np.testing.assert_allclose(result['retained_variation'], 1)
        np.testing.assert_allclose(result['total_error'], 0)

    def test_variance_magnitude_does_not_imply_fidelity(self):
        compressed = 2 * self.full.mean(0) - self.full
        result = variation_components(self.full, compressed)
        np.testing.assert_allclose(result['template_variance'], result['reference_variance'])
        np.testing.assert_allclose(result['retained_variation'], -3)


if __name__ == '__main__':
    unittest.main()
