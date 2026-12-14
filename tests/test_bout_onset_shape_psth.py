"""Validate duration-based neuron ordering and equal weighting of trials."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.tuning.bout_onset_shape_psth import bout_rate_order


class BoutRateOrderTest(unittest.TestCase):
    def test_exact_intervals_trial_weighting_and_zero_duration(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)
            cfg = OmegaConf.create(dict(source=directory, recording='test',
                                        baseline_start_s=-2., baseline_stop_s=-.5, bout_gap_s=.5))
            units = pd.DataFrame(dict(id=[10, 20], source_unit_row=[0, 1]))
            events = pd.DataFrame(dict(event_index=[0, 1, 2, 3],
                                       onset_s=[3., 6., 10., 14.], trial_index=[1, 1, 2, 3],
                                       condition=['left_reward'] * 4))
            events.to_csv(source / 'psth_bout_events.csv', index=False)
            selected = pd.concat([events.assign(unit_index=i, unit_id=unit_id)
                                  for i, unit_id in enumerate(units.id)])
            selected.to_csv(source / 'psth_selected_unit_bouts.csv', index=False)
            contacts = np.array([3., 3.5, 6., 6.5, 7., 10., 10.5, 14.])
            spikes = np.array([1., 2., 3., 3.25, 3.5, 4., 5., 6., 6.25, 6.75, 7., 10.])
            with patch('src.experiments.tuning.bout_onset_shape_psth.Recording') as mocked:
                recording = mocked.return_value.__enter__.return_value
                recording.info = {'origin_s': 100.}
                recording.events.side_effect = lambda side: contacts + 100. if side == 'left_lick' else np.array([])
                recording.spikes.side_effect = lambda row: spikes + 100. if row == 0 else np.array([])
                order = bout_rate_order(cfg, units, [1, 0])
                self.assertEqual(order.unit_id.tolist(), [10, 20])
                # Trial 1: mean(4 - 4/3, 3 - 4/3); trial 2: 2 Hz.
                np.testing.assert_allclose(order.mean_bout_rate_minus_baseline_hz, [25 / 12, 0.])
                np.testing.assert_array_equal(order.ordering_trials, [2, 2])
                np.testing.assert_array_equal(order.ordering_bouts, [3, 3])
                np.testing.assert_array_equal(order.excluded_zero_duration_bouts, [1, 1])
                selected.loc[selected.event_index.eq(3)].to_csv(
                    source / 'psth_selected_unit_bouts.csv', index=False)
                with self.assertRaisesRegex(ValueError, 'No positive-duration bouts'):
                    bout_rate_order(cfg, units, [0])


if __name__ == '__main__':
    unittest.main()
