"""Trial separation and training-only statistics for reconstruction validation."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.pooled_data import (
    CONDITIONS, load_cached, filter_cached_neurons, save_cached, response_masks,
)
from src.experiments.reconstruction.pooled_train import batches
from src.experiments.reconstruction.validation_data import (
    distributed_split, training_normalization, validation_records,
)


class TrialValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = OmegaConf.create(dict(baseline_start_s=-2., baseline_stop_s=-.5,
            baseline_prior_s=.5, response_start_s=-.5, response_stop_s=3.,
            response_bin_s=.1, bin_size_s=.02, scale_floor_hz=1.))
        self.split_cfg = OmegaConf.create(dict(fraction=.15, time_segments=10, candidates=200, seed=1701))
        self.trials = pd.DataFrame(dict(onset_s=np.arange(400) * 8.,
            condition=np.resize(CONDITIONS, 400), stored_trial_index=np.arange(400)))

    def test_holdout_is_reproducible_distributed_and_balanced(self):
        labels, segments = distributed_split(self.trials, self.split_cfg, self.data)
        again, _ = distributed_split(self.trials, self.split_cfg, self.data)
        np.testing.assert_array_equal(labels, again)
        self.assertEqual(np.sum(labels == 'validation'), 60)
        self.assertFalse(np.any(labels == 'purged'))
        for segment in range(10):
            held = np.flatnonzero((segments == segment) & (labels == 'validation'))
            self.assertEqual(len(held), 6)
            self.assertTrue(np.all(np.diff(held) == 1))
        counts = self.trials.loc[labels == 'validation', 'condition'].value_counts()
        self.assertEqual(len(counts), 4)
        self.assertLessEqual(np.max(np.abs(counts.to_numpy() - 15)), 1)

    def test_overlapping_raw_intervals_are_purged(self):
        trials = self.trials.copy()
        trials['onset_s'] = np.arange(400) * 2.
        labels, _ = distributed_split(trials, self.split_cfg, self.data)
        train = trials.onset_s.to_numpy()[labels == 'train']
        held = trials.onset_s.to_numpy()[labels == 'validation']
        self.assertTrue(np.any(labels == 'purged'))
        self.assertFalse(np.any((train[:, None] - 2 < held + 3) & (train[:, None] + 3 > held - 2)))

    def test_held_out_spikes_cannot_change_training_normalization(self):
        rng = np.random.default_rng(3)
        counts = rng.poisson(.2, (20, 6, 20)).astype(np.float32)
        baseline = rng.poisson(5, (20, 6)).astype(np.float32)
        train = np.arange(20) % 5 != 0
        base, scale, target = training_normalization(counts, baseline, train, self.data)
        counts[~train] += 100
        baseline[~train] += 100
        changed_base, changed_scale, changed_target = training_normalization(counts, baseline, train, self.data)
        np.testing.assert_array_equal(base[train], changed_base[train])
        np.testing.assert_array_equal(scale, changed_scale)
        np.testing.assert_array_equal(target[train], changed_target[train])
        self.assertFalse(np.array_equal(target[~train], changed_target[~train]))

    def test_batches_references_and_rare_groups_exclude_validation(self):
        labels, segments = distributed_split(self.trials, self.split_cfg, self.data)
        trials = self.trials.assign(split=labels, time_segment=segments)
        torch.manual_seed(3)
        record = dict(trials=trials, counts=torch.poisson(torch.ones(400, 6, 20)),
            baseline=torch.ones(400, 6), scale=torch.ones(6), targets=torch.randn(400, 6, 4),
            events=torch.zeros(400, 2, 20), units=pd.DataFrame(dict(id=range(6))))
        cfg = OmegaConf.create(dict(seed=17, masking=dict(fraction=.35, block_bins=2)))
        subsets = validation_records(record, cfg)
        record['counts'][labels == 'validation'] += 100
        record['targets'][labels == 'validation'] += 100
        changed = validation_records(record, cfg)
        for name in ['reference_mean', 'reference_shape_mean', 'reference_rate_mean',
                     'infrequent_response_group', 'top10_trial_spike_fraction']:
            np.testing.assert_array_equal(subsets['validation'][name], changed['validation'][name])
        sampled = torch.cat([rows for _, rows in batches({'session': subsets['train']}, 8, np.random.default_rng(17))]).numpy()
        sampled_ids = subsets['train']['trials'].stored_trial_index.iloc[sampled].to_numpy()
        np.testing.assert_array_equal(np.sort(sampled_ids), np.flatnonzero(labels == 'train'))
        self.assertFalse(set(sampled_ids) & set(subsets['validation']['trials'].stored_trial_index))

    def test_cached_resume_recreates_split_masks_and_training_references(self):
        labels, segments = distributed_split(self.trials, self.split_cfg, self.data)
        trials = self.trials.assign(split=labels, time_segment=segments)
        rng = np.random.default_rng(5)
        counts = rng.poisson(.3, (400, 6, 20)).astype(np.float32)
        raw_baseline = rng.poisson(5, (400, 6)).astype(np.float32)
        baseline, scale, targets = training_normalization(counts, raw_baseline, labels == 'train', self.data)
        record = dict(trials=trials, units=pd.DataFrame(dict(id=range(6))),
            counts=torch.from_numpy(counts), baseline=torch.from_numpy(baseline),
            scale=torch.from_numpy(scale), targets=torch.from_numpy(targets), events=torch.zeros(400, 2, 20))
        cfg = OmegaConf.create(dict(seed=17, masking=dict(fraction=.35, block_bins=2),
            data=dict(recordings=[dict(date='example')], bin_size_s=.02, response_bin_s=.1)))
        original = validation_records(record, cfg)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            directory = output / 'recordings' / 'example'
            directory.mkdir(parents=True)
            (output / 'cache').mkdir()
            record['trials'].to_csv(directory / 'trials.csv', index=False)
            record['units'].to_csv(directory / 'units.csv', index=False)
            np.savez(output / 'cache' / 'example.npz', counts=counts.astype(np.uint16),
                     baseline_hz=baseline, scale_hz=scale, events=record['events'].numpy())
            restored = validation_records(load_cached(cfg, output)['example'], cfg)
        for split in original:
            for name in ('counts', 'targets', 'baseline', 'scale', 'weights', 'diagnostic_mask'):
                torch.testing.assert_close(original[split][name], restored[split][name], atol=0, rtol=0)
            for name in ('reference_mean', 'reference_shape_mean', 'reference_rate_mean', 'infrequent_response_group'):
                np.testing.assert_array_equal(original[split][name], restored[split][name])

    def test_neuron_qc_preserves_ids_arrays_and_original_masks_through_reload(self):
        cfg = OmegaConf.create(dict(seed=17, masking=dict(fraction=.35, block_bins=2),
            unit_filter=dict(finite_drift_ptp=True, default_qc=True),
            data=dict(recordings=[dict(date='example')], bin_size_s=.02, response_bin_s=.1)))
        counts = torch.arange(8 * 7 * 20).reshape(8, 7, 20).float() % 9
        baseline = torch.arange(8 * 7).reshape(8, 7).float()
        scale = torch.arange(1, 8).float()
        targets = (counts.reshape(8, 7, 4, 5).sum(-1) / .1 - baseline[..., None]) / scale[None, :, None]
        masks = response_masks(targets.shape, .35, 2, 10017)
        trials = pd.DataFrame(dict(condition=CONDITIONS * 2, split=['train'] * 4 + ['validation'] * 4))
        units = pd.DataFrame(dict(id=[101, 7, 42, 96, 8, 61, 15], ccf_acronym=['CP'] * 7,
            drift_ptp=[1., np.nan, 2., np.inf, 3., 4., 5.],
            default_qc=[True, True, False, True, True, pd.NA, True]))
        record = dict(counts=counts.clone(), baseline=baseline.clone(), scale=scale.clone(),
            targets=targets.clone(), events=torch.zeros(8, 2, 20), trials=trials, units=units)
        audit = filter_cached_neurons(record, cfg)
        keep = [0, 4, 6]
        self.assertEqual(record['units'].id.tolist(), [101, 8, 15])
        self.assertEqual(audit.loc[audit.retained, 'id'].tolist(), [101, 8, 15])
        torch.testing.assert_close(record['counts'], counts[:, keep])
        torch.testing.assert_close(record['baseline'], baseline[:, keep])
        torch.testing.assert_close(record['scale'], scale[keep])
        torch.testing.assert_close(record['targets'], targets[:, keep])
        torch.testing.assert_close(record['diagnostic_mask'], masks[:, keep])
        self.assertFalse(torch.equal(record['diagnostic_mask'], response_masks((8, 3, 4), .35, 2, 10017)))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            directory = output / 'recordings' / 'example'
            directory.mkdir(parents=True)
            (output / 'cache').mkdir()
            record['units'].to_csv(directory / 'units.csv', index=False)
            trials.to_csv(directory / 'trials.csv', index=False)
            save_cached(record, output / 'cache' / 'example.npz')
            restored = load_cached(cfg, output)['example']
            torch.testing.assert_close(restored['targets'], targets[:, keep])
            torch.testing.assert_close(restored['diagnostic_mask'], masks[:, keep])
            subsets = validation_records(restored, cfg)
            torch.testing.assert_close(subsets['train']['diagnostic_mask'], masks[:4, keep])
            torch.testing.assert_close(subsets['validation']['diagnostic_mask'], masks[4:, keep])

    def test_neuron_qc_rejects_empty_population(self):
        cfg = OmegaConf.create(dict(unit_filter=dict(finite_drift_ptp=True, default_qc=True)))
        record = dict(units=pd.DataFrame(dict(id=[1, 2, 3], drift_ptp=[np.nan] * 3,
                                             default_qc=[True] * 3)))
        with self.assertRaisesRegex(ValueError, 'fewer than three'):
            filter_cached_neurons(record, cfg)


if __name__ == '__main__':
    unittest.main()
