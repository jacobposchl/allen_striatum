"""Checks for masked-data leakage, true subspace recovery, and split overlap."""
import unittest
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.experiments.responses.shared_temporal_data import split_trials
from src.experiments.responses.shared_temporal_factors import fit_basis, infer_weights, time_masks


class SharedTemporalFactorTests(unittest.TestCase):
    def test_masked_values_do_not_influence_prediction(self):
        t = np.linspace(0, 2*np.pi, 80, endpoint=False)
        basis = np.array([np.sin(t), np.cos(t)])*np.sqrt(2)
        observed = np.ones(80, bool)
        observed[20:35] = False
        y = np.array([5+2*basis[0]-basis[1], 3-basis[0]+4*basis[1]])
        prior = np.zeros((2, 2))
        pred, offset, weights = infer_weights(y, basis, prior, observed, 0)
        np.testing.assert_allclose(pred, y, atol=1e-10)
        corrupted = y.copy(); corrupted[:, ~observed] = 1e10
        other, _, _ = infer_weights(corrupted, basis, prior, observed, 0)
        np.testing.assert_array_equal(pred, other)
        shifted, other_offset, other_weights = infer_weights(y+17, basis, prior, observed, 0)
        np.testing.assert_allclose(weights, other_weights, atol=1e-10)
        np.testing.assert_allclose(other_offset, offset+17, atol=1e-10)
        np.testing.assert_allclose(shifted, pred+17, atol=1e-10)

    def test_split_purges_neural_overlap(self):
        cues = np.arange(60)*4.
        split = split_trials(cues, [-3, 5], .6, .2)
        for a, b in [('train', 'validation'), ('validation', 'test')]:
            self.assertLessEqual((cues[split == a]+5).max(), (cues[split == b]-3).min())
        self.assertGreater(np.sum(split == 'purged'), 0)

    def test_temporal_masks_have_guard(self):
        cfg = OmegaConf.create(dict(mask_block_s=.25, mask_guard_s=.1,
                                    bin_size_s=.05, mask_phases=5, ranks=[0, 2, 8]))
        masks = time_masks(110, cfg)
        np.testing.assert_array_equal(np.sum([m[1] for m in masks], axis=0), np.ones(110))
        for observed, target in masks:
            self.assertFalse(np.any(observed & target))
            for i in np.flatnonzero(target):
                self.assertFalse(observed[max(0, i-2):i+3].any())

    def test_recovers_shared_shape_with_independent_trial_weights(self):
        rng = np.random.default_rng(8)
        bins, trials = 60, 1000
        shape = np.cos(np.pi*(np.arange(bins)+.5)/bins)*np.sqrt(2)
        gains = rng.normal(0, 1, (3, trials))
        rates = 100+10*gains[:, :, None]*shape
        counts = rng.poisson(np.maximum(rates, 1)*.1)
        session = dict(counts=counts, split=np.repeat('train', trials),
                       indices=np.arange(3), units=pd.DataFrame(index=np.arange(3)))
        model = fit_basis([session], OmegaConf.create(dict(temporal_basis_size=10, bin_size_s=.1)))
        correlation = abs(model['basis'][0] @ shape/bins)
        self.assertGreater(correlation, .99)
        np.testing.assert_allclose(model['basis'].mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(model['basis'] @ model['basis'].T/bins, np.eye(10), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
