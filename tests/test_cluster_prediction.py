"""Numerical checks for hidden-bin template evaluation."""
import unittest

import numpy as np

from src.experiments.reconstruction.cluster_prediction import block_errors, response_templates, score_units


class ClusterPredictionTests(unittest.TestCase):
    def test_templates_average_only_supplied_training_pairs(self):
        prediction = np.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]], [[100., 100.], [200., 200.]]])
        labels = np.array([[0, 1], [0, 1], [0, 1]])
        expected = np.array([[3., 4.], [5., 6.]])
        np.testing.assert_allclose(response_templates(prediction[:2], labels[:2], 2), expected)
        prediction[2] *= -100
        np.testing.assert_allclose(response_templates(prediction[:2], labels[:2], 2), expected)
        with self.assertRaises(ValueError):
            response_templates(prediction[:2], np.zeros((2, 2), int), 2)

    def test_visible_values_do_not_affect_hidden_scores(self):
        target = np.arange(24., dtype=float).reshape(3, 2, 4)
        prediction = target + 1
        hidden = np.zeros_like(target, dtype=bool)
        hidden[..., ::2] = True
        blocks = np.array([0, 0, 1])
        first, counts = block_errors(target, prediction, hidden, blocks)
        target[~hidden] = 1e9
        second, other_counts = block_errors(target, prediction, hidden, blocks)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(counts, other_counts)
        np.testing.assert_allclose(first, counts)

    def test_unit_weighting_reference_and_perfect_prediction(self):
        counts = np.array([2., 100.])
        reference_sse = np.array([4., 100.])
        mse, r2 = score_units(reference_sse, counts, reference_sse)
        self.assertEqual(mse.mean(), 1.5)
        np.testing.assert_array_equal(r2, 0)
        mse, r2 = score_units(np.zeros(2), counts, reference_sse)
        np.testing.assert_array_equal(mse, 0)
        np.testing.assert_array_equal(r2, 1)
        self.assertTrue(np.isnan(score_units(np.array([0.]), np.array([1.]), np.array([0.]))[1][0]))

    def test_block_multiplicity_equals_explicit_resampling(self):
        target = np.arange(24., dtype=float).reshape(3, 2, 4)
        prediction = np.zeros_like(target)
        hidden = np.ones_like(target, dtype=bool)
        blocks = np.array([0, 0, 1])
        sse, counts = block_errors(target, prediction, hidden, blocks)
        selected = np.array([0, 1, 0, 1, 2])
        expanded, exposures = block_errors(target[selected], prediction[selected], hidden[selected], np.zeros(5))
        np.testing.assert_allclose(np.array([2, 1]) @ sse, expanded[0])
        np.testing.assert_allclose(np.array([2, 1]) @ counts, exposures[0])


if __name__ == '__main__':
    unittest.main()
