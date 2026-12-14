"""Ensure neuron–trial averages preserve identities and weight individual trials."""
import unittest
import numpy as np
import pandas as pd

from src.experiments.reconstruction.neuron_trial_averages import average_latents, outcome_differences


class NeuronTrialAverageTests(unittest.TestCase):
    def test_unequal_outcome_counts_preserve_neurons_and_trial_weights(self):
        joint = np.array([[[2., 4.], [20., 40.]], [[4., 8.], [40., 80.]],
                          [[12., 18.], [120., 180.]]], dtype=np.float32)
        overall, grouped = average_latents(joint, ['Reward', 'Reward', 'Omission'])
        np.testing.assert_allclose(grouped[0], [[3., 6.], [30., 60.]])
        np.testing.assert_allclose(grouped[1], [[12., 18.], [120., 180.]])
        np.testing.assert_allclose(overall, [[6., 10.], [60., 100.]])
        self.assertFalse(np.allclose(overall, grouped.mean(0)))

    def test_missing_outcome_or_nonfinite_latent_is_rejected(self):
        joint = np.ones((3, 2, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            average_latents(joint, ['Reward'] * 3)
        joint[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            average_latents(joint, ['Reward', 'Reward', 'Omission'])

    def test_reward_minus_omission_matches_ids_despite_shuffled_rows(self):
        frame = pd.DataFrame(dict(unit_id=[8, 2, 2, 8],
            outcome=['Omission', 'Reward', 'Omission', 'Reward'],
            latent_000=[10., 3., 5., 16.], latent_001=[2., 9., 1., -4.]))
        result = outcome_differences(frame)
        self.assertEqual(result.unit_id.tolist(), [2, 8])
        np.testing.assert_array_equal(result[['latent_000', 'latent_001']], [[-2., 8.], [6., -6.]])

    def test_outcome_differences_reject_missing_neuron_pair(self):
        frame = pd.DataFrame(dict(unit_id=[1, 2], outcome=['Reward', 'Omission'], latent_000=[1., 2.]))
        with self.assertRaisesRegex(ValueError, 'identities differ'):
            outcome_differences(frame)


if __name__ == '__main__':
    unittest.main()
