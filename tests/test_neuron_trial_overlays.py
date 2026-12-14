"""Check history boundaries, literal odds, and unavailable previous outcomes."""
import unittest

import numpy as np
import pandas as pd

from src.experiments.reconstruction.neuron_trial_overlays import preceding_task_history


class TrialOverlayHistoryTests(unittest.TestCase):
    def trials(self, rewards):
        n = len(rewards)
        return pd.DataFrame(dict(stored_trial_index=np.arange(n), goCue_start_time=np.arange(n) * 10.,
            outcome_time=np.arange(n) * 10. + 1., rewarded=rewards, usable=True, animal_response=0))

    def test_literal_ratio_excludes_current_trial(self):
        trials = self.trials([1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0])
        result = preceding_task_history(trials)
        self.assertEqual(result.loc[3, 'previous_3_reward_omission_ratio'], 2.)
        self.assertEqual(result.loc[5, 'previous_5_reward_omission_ratio'], 2 / 3)
        self.assertEqual(result.loc[10, 'previous_10_reward_omission_ratio'], 1.)
        trials.loc[3:, 'rewarded'] = 1
        changed = preceding_task_history(trials)
        self.assertEqual(changed.loc[3, 'previous_3_reward_omission_ratio'], 2.)
        self.assertEqual(changed.loc[3, 'previous_trial_rewarded'], 1.)

    def test_no_omissions_is_infinite_not_missing(self):
        result = preceding_task_history(self.trials([1] * 12))
        self.assertTrue(result.loc[:2, 'previous_3_reward_omission_ratio'].isna().all())
        self.assertTrue(np.isposinf(result.loc[3:, 'previous_3_reward_omission_ratio']).all())
        self.assertTrue(np.isnan(result.loc[0, 'previous_trial_rewarded']))
        zero = preceding_task_history(self.trials([0] * 12))
        self.assertEqual(zero.loc[10, 'previous_10_reward_omission_ratio'], 0.)

    def test_no_choice_invalidates_window_without_skipping_task_rows(self):
        trials = self.trials([1] * 12)
        trials.loc[3, 'animal_response'] = 2
        result = preceding_task_history(trials)
        self.assertTrue(np.isnan(result.loc[4, 'previous_trial_rewarded']))
        self.assertTrue(result.loc[4:6, 'previous_3_reward_omission_ratio'].isna().all())
        self.assertTrue(np.isposinf(result.loc[7, 'previous_3_reward_omission_ratio']))
        # A subset of plotted trials retains the original task history.
        self.assertTrue(np.isposinf(result.loc[[0, 3, 7], 'previous_3_reward_omission_ratio'].iloc[-1]))

    def test_future_outcome_is_rejected(self):
        trials = self.trials([1] * 12)
        trials.loc[0, 'outcome_time'] = 20.
        with self.assertRaisesRegex(ValueError, 'after the current cue'):
            preceding_task_history(trials)


if __name__ == '__main__':
    unittest.main()
