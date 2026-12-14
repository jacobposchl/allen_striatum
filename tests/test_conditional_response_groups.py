import unittest
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.reconstruction.conditional_groups import fit_contexts, masked_mean, score_predictions


class ConditionalResponseGroupTests(unittest.TestCase):
    def test_heldout_values_do_not_change_training_contexts(self):
        states = np.array([[-2., 0.], [-2.1, .1], [2., 0.], [2.1, .1], [0., 0.]])
        train = np.array([True, True, True, True, False])
        minutes = np.arange(5)
        labels, first = fit_contexts(states, train, minutes, 2, 17)
        states[-1] = [999., -999.]
        changed, second = fit_contexts(states, train, minutes, 2, 17)
        np.testing.assert_array_equal(labels[train], changed[train])
        np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)


    def test_masked_mean_excludes_visible_bins_and_marks_missing(self):
        values = np.array([[[2., 999., 5.]], [[4., 6., 999.]]])
        mask = np.array([[[True, False, False]], [[True, True, False]]])
        result = masked_mean(values, mask)
        np.testing.assert_allclose(result[0, :2], [3., 6.])
        assert np.isnan(result[0, 2])


    def test_scores_use_hidden_bins_only(self):
        targets = np.array([[[2., 999.]], [[4., 999.]]])
        masks = np.array([[[True, False]], [[True, False]]])
        trials = pd.DataFrame({'time_segment': [0, 1], 'stored_trial_index': [10, 20]})
        scores, unit, trial = score_predictions(targets, masks,
            {'Training mean': np.zeros((1, 2)), 'Perfect hidden': np.array([[[2., -999.]], [[4., -999.]]])},
            trials, pd.DataFrame({'id': [159]}), OmegaConf.create({'seed': 42, 'bootstrap_samples': 50}))
        assert scores.hidden_mse.tolist() == [10., 0.]
        assert scores.improvement_percent.tolist() == [0., 100.]
        assert unit.mse.tolist() == [10., 0.]
        assert trial.index.tolist() == [10, 20]


if __name__ == "__main__":
    unittest.main()
