"""History must precede the current outcome and survive opposite-choice trials."""
import unittest
import numpy as np
import pandas as pd
from src.experiments.reconstruction.r6_omission_history import same_choice_history


class SameChoiceHistoryTests(unittest.TestCase):
    def test_separate_side_streaks_and_no_choice(self):
        frame = pd.DataFrame({'stored_trial_index': range(9),
            'animal_response': [0, 1, 0, 1, 2, 0, 1, 0, 0],
            'rewarded': [1, 1, 0, 0, 0, 0, 1, 1, 0], 'auto_waterL': 0, 'auto_waterR': 0})
        result = same_choice_history(frame).set_index('stored_trial_index')
        self.assertTrue(np.isnan(result.loc[0, 'prior_same_choice_omissions']))
        self.assertEqual(result.loc[7, 'prior_same_choice_omissions'], 2)
        self.assertEqual(result.loc[6, 'prior_same_choice_omissions'], 1)
        self.assertEqual(result.loc[8, 'prior_same_choice_omissions'], 0)
        self.assertNotIn(4, result.index)

    def test_unknown_outcome_censors_until_reward(self):
        frame = pd.DataFrame({'stored_trial_index': range(5), 'animal_response': 0,
            'rewarded': [1, -1, 0, 1, 0], 'auto_waterL': 0, 'auto_waterR': 0})
        result = same_choice_history(frame)
        self.assertTrue(result.loc[2:3, 'prior_same_choice_omissions'].isna().all())
        self.assertEqual(result.loc[4, 'prior_same_choice_omissions'], 0)


if __name__ == '__main__':
    unittest.main()
