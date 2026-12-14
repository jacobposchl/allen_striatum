"""Check matched enrichment baselines, paired uncertainty, and serial controls."""
import unittest

import numpy as np
import pandas as pd

from src.experiments.forecasting.cue_reward_neighbors import enrichment, neighbor_graph
from src.experiments.forecasting.neighbor_comparison import block_bootstrap, circular_null


class NeighborComparisonTests(unittest.TestCase):
    def test_eligible_chance_uses_original_trial_gaps(self):
        trial_ids = np.array([0, 1, 5, 8, 9])
        table = pd.DataFrame({'stored_trial_index': trial_ids})
        labels = np.array([0, 0, 0, 1, 1])
        positions = np.array([0., 2., 3., 6., 10.])
        distance = abs(positions[:, None] - positions[None, :])
        query, eligible, nearest = neighbor_graph(distance, table, 'all_trials', 1, 2)
        observed, chance = enrichment(labels[:, None] == labels[None, :], query, eligible, nearest, 2)
        for i in range(len(labels)):
            references = [j for j in range(len(labels)) if abs(trial_ids[i] - trial_ids[j]) > 1]
            neighbors = sorted(references, key=lambda j: distance[i, j])[:2]
            self.assertAlmostEqual(chance[i], np.mean(labels[references] == labels[i]))
            self.assertAlmostEqual(observed[i], np.mean(labels[neighbors] == labels[i]))
            self.assertNotIn(i, nearest[i])

    def test_paired_bootstrap_preserves_exact_model_differences(self):
        times = np.arange(30.)
        chance = np.linspace(.3, .6, 30)
        observed = np.column_stack([chance, chance * 1.2, chance])
        samples = block_bootstrap(observed, chance, times, 100, 10, 3)
        np.testing.assert_allclose(samples[:, 0], 1)
        np.testing.assert_allclose(samples[:, 1] - samples[:, 0], .2)
        np.testing.assert_allclose(samples[:, 0], samples[:, 2])

    def test_circular_null_matches_direct_enrichment(self):
        labels = np.array([0, 0, 1, 1, 0, 1])
        table = pd.DataFrame({'stored_trial_index': np.arange(6)})
        distance = abs(np.arange(6)[:, None] - np.arange(6)[None, :])
        query, eligible, nearest = neighbor_graph(distance, table, 'all_trials', 0, 2)
        null = circular_null(labels, eligible, [nearest, nearest], 2)
        for i in range(1, len(labels)):
            shifted = np.roll(labels, i)
            observed, chance = enrichment(shifted[:, None] == shifted[None, :], query, eligible, nearest, 2)
            np.testing.assert_allclose(null[i - 1], observed.mean() / chance.mean())


if __name__ == '__main__':
    unittest.main()
