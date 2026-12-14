"""Regression checks for raw timing defects and direct scientific exports."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import zarr
from temporaldata import Interval

from preprocess.allen_striatum_active.pipeline import availability
from preprocess.allen_striatum_active.recording_timing import recording_timing
from preprocess.allen_striatum_active.session_extractor import add_trials, add_timeseries_views
from preprocess.allen_striatum_active.signal_domains import selection, virtual_rows
from preprocess.allen_striatum_active.utils import copy_array, data_group, discover
from src.data.recording import Recording
from src.data.schema import SCHEMA_VERSION


class ActivePreprocessingTests(unittest.TestCase):
    def test_lfp_summary_distinguishes_source_presence_from_usable_data(self):
        source = zarr.group()
        source.create_group('processing/ecephys/LFP')
        with tempfile.TemporaryDirectory() as directory, h5py.File(Path(directory) / 'test.h5', 'w') as file:
            series = file.create_group('signals/processing/ecephys/LFP/series')
            series.attrs['available'] = False
            self.assertTrue(availability(source, file)['source_lfp_present'])
            self.assertFalse(availability(source, file)['lfp'])
            series['timestamps'] = np.arange(5.)
            series['data'] = np.ones((5, 2))
            series.attrs['available'] = True
            self.assertTrue(availability(source, file)['lfp'])

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'recording.h5'

    def source(self, gap=True):
        source = zarr.group()
        times = np.arange(0, 20, .1)
        if gap:
            times = times[(times < 10) | (times >= 12)]
        source['units/spike_times'] = times
        for key, values in dict(start_time=[0, 1, 13], stop_time=[1, 9, 10],
                                tags=np.array(['baseline', 'behavior', 'optotagging']), tags_index=[1, 2, 3]).items():
            source['intervals/epochs/' + key] = np.asarray(values)
        source['stimulus/presentation/Opto Stim/start_time'] = np.array([13., 14.])
        source['stimulus/presentation/Opto Stim/stop_time'] = np.array([13.21, 14.21])
        source['processing/ecephys/LFP/first/timestamps'] = np.arange(0, 10, .1)
        source['processing/ecephys/LFP/second/timestamps'] = np.arange(12, 20, .1)
        return source

    def test_combined_recording_retains_gap_and_repairs_only_bad_epoch(self):
        result = recording_timing(self.source(), {})
        intervals = np.asarray(result['recording_intervals'])
        self.assertEqual(len(intervals), 2)
        self.assertAlmostEqual(intervals[0, 1], 9.9)
        self.assertAlmostEqual(intervals[1, 0], 12.)
        self.assertEqual(result['epoch_intervals']['behavior'], [[1., 9.]])
        self.assertEqual(result['epoch_intervals']['optotagging'][0][0], 13.)
        self.assertEqual(len(result['timing_corrections']), 1)

    def test_unexplained_spike_gap_is_not_assumed_to_be_acquisition_gap(self):
        source = self.source()
        del source['processing/ecephys/LFP']
        with self.assertRaisesRegex(ValueError, 'Unresolved population-wide'):
            recording_timing(source, {})

    def test_backward_jump_only_disables_affected_domain(self):
        times = np.array([0., 1., 2., 3., 5., 4., 6.])
        self.assertTrue(selection(times, [[0, 3]])[2]['available'])
        self.assertFalse(selection(times, [[3, 7]])[2]['available'])
        self.assertFalse(selection(times, [[0, 3]], timing_blocked=True)[2]['available'])
        self.assertFalse(selection(times, [[10, 11]])[2]['available'])

    def test_unaligned_lfp_is_metadata_only(self):
        source = zarr.group()
        source['ecephys/LFP/series/timestamps'] = np.arange(5.)
        source['ecephys/LFP/series/data'] = np.ones((5, 2))
        with h5py.File(self.path, 'w') as f:
            target = data_group(f, 'signals')
            add_timeseries_views(source, target, [], dict(recording_intervals=[[100, 200]],
                                                         epoch_intervals={'behavior': [[100, 150]]}), {})
            group = f['signals/ecephys/LFP/series']
            self.assertFalse(group.attrs['available'])
            self.assertNotIn('data', group)
            self.assertNotIn('timestamps', group)

    def test_compression_is_lossless_and_domain_hash_is_not_full_array_hash(self):
        source = zarr.group()
        values = np.arange(240., dtype=np.float64).reshape(20, 3, 4)
        values[2, 1, 1] = np.nan
        source['values'] = values
        with h5py.File(self.path, 'w') as f:
            dataset = copy_array(source['values'], f)
            np.testing.assert_array_equal(dataset[:], values)
            self.assertEqual(dataset.compression, 'lzf')
            view = f.create_group('view')
            virtual_rows(view, 'values', dataset, [[2, 4]])
            np.testing.assert_array_equal(view['values'][:], values[2:4])
            self.assertNotIn('source_sha256', view['values'].attrs)
        moved = self.path.with_name('moved.h5')
        self.path.rename(moved)
        with h5py.File(moved) as f:
            np.testing.assert_array_equal(f['view/values'][:], values[2:4])

    def test_trial_mapping_preserves_early_outcome_and_flags_it(self):
        source = zarr.group()
        fields = dict(id=[7], start_time=[1.], stop_time=[3.], go_cue_start_time=[2.],
                      reward_outcome_time=[1.999], animal_response=[0.],
                      reward_left=[True], reward_right=[False], reward_outcome=[True])
        for k, v in fields.items():
            source['intervals/trials/' + k] = np.asarray(v)
        with h5py.File(self.path, 'w') as f:
            add_trials(f, source, [])
            self.assertTrue(f['trials/outcome_precedes_cue'][0])
            self.assertEqual(f['trials/reward_outcome_time'][0], 1.999)
            self.assertEqual(f['trials/goCue_start_time'][0], 2.)
            self.assertTrue(f['trials/rewarded_historyL'][0])
        source['intervals/trials/reward_outcome'][:] = False
        with h5py.File(self.path, 'w') as f:
            with self.assertRaisesRegex(ValueError, 'disagree'):
                add_trials(f, source, [])

    def test_discovery_does_not_rename_combined_recording_to_recording1(self):
        root = Path(self.directory.name)
        asset = root / 'ecephys_745505_2024-12-12_12-20-13_nwb'
        (asset / 'ecephys_745505_2024-12-12_12-20-13_experiment1_recording.nwb').mkdir(parents=True)
        self.assertEqual(discover(root)[0]['recording'], 'experiment1_recording')

    def test_reader_full_and_pre_opto_domains_preserve_gaps(self):
        info = dict(id='test', animal='1', session='test', recording='experiment1_recording',
                    clock=dict(origin_s=0., duration_s=20.))
        with h5py.File(self.path, 'w') as f:
            f.attrs.update(active_schema_version=SCHEMA_VERSION, complete=True)
            for name in ['subject', 'session', 'units']:
                f.create_group(name)
            f.create_group('provenance').attrs['recording_json'] = json.dumps(info)
            g = f.create_group('intervals')
            g.attrs.update(opto_onset_s=15., opto_onset_available=True)
            Interval(start=np.array([0., 12.]), end=np.array([10., 20.])).to_hdf5(g.create_group('recording'))
        with Recording(self.path) as recording:
            np.testing.assert_array_equal(recording.intervals('full'), [[0, 10], [12, 20]])
            np.testing.assert_array_equal(recording.intervals('pre_opto'), [[0, 10], [12, 15]])


if __name__ == '__main__':
    unittest.main()
