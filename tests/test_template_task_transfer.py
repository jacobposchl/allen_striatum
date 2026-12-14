"""Temporal target construction uses actual task IDs and excludes future cues."""
import unittest
import numpy as np
import pandas as pd
from src.experiments.reconstruction.template_task_transfer import behavior_targets


class TemplateTaskTargetsTests(unittest.TestCase):
    def test_targets_use_behavior_trials_missing_from_neural_table(self):
        full = pd.DataFrame({'stored_trial_index': np.arange(9), 'animal_response': np.arange(9) % 2,
            'rewarded': np.arange(9) % 2, 'auto_waterL': 0, 'auto_waterR': 0,
            'goCue_start_time': np.arange(9) * 10., 'outcome_time': np.arange(9) * 10. + 1})
        trials = full.iloc[[5, 7]].copy().reset_index(drop=True)
        trials['onset_s'] = trials.goCue_start_time + 1
        trials['bout_duration_s'] = .5
        trials['reward_probabilityL'] = .4
        trials['reward_probabilityR'] = .7
        targets, _, fields = behavior_targets(trials, full, 5)
        np.testing.assert_array_equal(targets['next_choice'], [0, 0])
        np.testing.assert_array_equal(targets['previous_choice'], [0, 0])
        np.testing.assert_allclose(targets['reward_history'], [.4, .4])
        self.assertNotIn('reward', fields['outcome'])
        self.assertNotIn('right', fields['choice'])
        full.loc[6, 'goCue_start_time'] = 52
        targets, _, _ = behavior_targets(trials, full, 5)
        self.assertTrue(np.isnan(targets['next_choice'][0]))
        self.assertTrue(np.isnan(targets['next_outcome'][0]))


if __name__ == '__main__':
    unittest.main()
