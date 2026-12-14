"""Numerical checks for baseline subtraction and signed cosine geometry."""
import unittest
import numpy as np
import pandas as pd
from src.experiments.tuning.bout_response_vectors import trial_vectors, distance_matrix, joint_indices


class ResponseVectorTest(unittest.TestCase):
    def test_trial_weighting_and_baseline(self):
        spikes = np.array([1., 2., 3., 3.25, 3.5, 4., 5., 6., 6.25, 6.75, 7., 10.])
        ids, vectors = trial_vectors(spikes, np.array([3., 6., 10.]), np.array([1, 1, 2]),
                                     np.array([0., .5, 1.]), np.array([-2., -.5]))
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(vectors, [[8/3, 2/3], [2, 0]])

    def test_sign_scale_and_zero_vector(self):
        values = np.array([[1., -1., 0.], [8., -8., 0.], [-1., 1., 0.], [1., 1., 0.]])
        distances = distance_matrix(values)
        np.testing.assert_allclose(distances[0], [0, 0, 2, 1], atol=1e-14)
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            distance_matrix(np.zeros((2, 3)))

    def test_joint_requires_all_families_in_fixed_order(self):
        points = pd.DataFrame({'unit_id': [20, 10, 10, 10, 10],
                               'condition': ['left_reward', 'right_omission', 'left_reward',
                                             'left_omission', 'right_reward']})
        np.testing.assert_array_equal(joint_indices(points), [[2, 4, 3, 1]])


if __name__ == '__main__':
    unittest.main()
