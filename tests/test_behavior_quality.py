import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from preprocess.allen_striatum_active.behavior_quality import compute_behavior_quality, write_behavior_quality


class BehaviorQualityTests(unittest.TestCase):
    def test_domains_missing_data_and_annotation_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory)/'units.h5', 'w') as file:
                # Short ISI across the recording gap must not count; opto spikes are excluded.
                trains = [np.array([.1, .101, .9995, 1.0001, 1.5, 3., 3.001]),
                          np.array([.1]), np.array([]), np.array([.1, .5]),
                          np.array([.1, .5]), np.array([.1, .5]), np.array([.1, .5])]
                units = file.create_group('units')
                units['id'] = np.arange(len(trains))
                units['presence_ratio'] = [.9, .9, .9, .9, .8, .9, np.nan]
                units['amplitude_cutoff'] = [.01, .01, .01, .01, .01, .1, .01]
                units['default_qc'] = np.zeros(len(trains), dtype=bool)
                index = file.create_group('spike_index')
                index['offsets'] = np.r_[0, np.cumsum([len(x) for x in trains])]
                index['timestamps'] = np.concatenate(trains)
                for name, windows in [('intervals/behavior', [[0., 2.]]),
                                      ('intervals/recording', [[0., 1.], [1.00005, 4.]]),
                                      ('spikes/domain', [[0., 4.]])]:
                    group = file.create_group(name)
                    group['start'], group['end'] = np.array(windows).T
                file.create_group('quality')['original_annotation'] = np.arange(7)
                values = compute_behavior_quality(file)
                self.assertEqual(values['violations'][0], 1)
                self.assertEqual(values['spike_count'][0], 5)
                self.assertAlmostEqual(values['isi_violations_ratio_behavior'][0],
                                       1.99995/(.003*25))
                self.assertTrue(np.isnan(values['isi_violations_ratio_behavior'][1:3]).all())
                np.testing.assert_array_equal(values['default_qc_behavior'],
                                               [False, False, False, True, False, False, False])
                self.assertEqual(write_behavior_quality(file, values), 2)
                self.assertEqual(write_behavior_quality(file, values), 0)
                np.testing.assert_array_equal(file['units/default_qc'][:], np.zeros(7, bool))
                np.testing.assert_array_equal(file['quality/original_annotation'][:], np.arange(7))
                self.assertEqual(file['quality/default_qc_behavior'].dtype, np.dtype(bool))
                changed = dict(values, default_qc_behavior=~values['default_qc_behavior'])
                with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
                    write_behavior_quality(file, changed)


if __name__ == '__main__':
    unittest.main()
