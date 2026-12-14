"""Check temporal leakage guards for behavioral decoding."""
import unittest
import numpy as np
from src.experiments.reconstruction.response_family_decoding import purged_training


class PurgedTrialTests(unittest.TestCase):
    def test_all_training_footprints_are_disjoint(self):
        ids = np.arange(80)
        test = np.arange(30, 40)
        train = purged_training(np.arange(80), test, ids, 5)
        self.assertEqual(train.tolist(), list(range(24)) + list(range(46, 80)))
        held = set(range(25, 41))
        for row in train:
            self.assertFalse(set(range(ids[row] - 5, ids[row] + 2)) & held)

    def test_purge_uses_original_task_ids_across_missing_trials(self):
        ids = np.array([0, 1, 2, 20, 21, 22, 40, 41, 42])
        train = purged_training(np.arange(9), np.array([3, 4, 5]), ids, 5)
        self.assertEqual(train.tolist(), [0, 1, 2, 6, 7, 8])

    def test_candidates_cannot_reintroduce_outer_test_rows(self):
        ids = np.arange(80)
        candidates = np.r_[np.arange(20), np.arange(50, 80)]
        train = purged_training(candidates, np.arange(10, 15), ids, 5)
        self.assertTrue(set(train).issubset(set(candidates)))


if __name__ == '__main__':
    unittest.main()
