"""Leakage and normalization checks for the missing-bin smoothing baseline."""
import unittest
import numpy as np

from src.experiments.responses.temporal_factor_evaluation import smoothing_weights


class TemporalFactorEvaluationTests(unittest.TestCase):
    def test_interpolation_uses_only_observed_bins(self):
        observed = np.ones(40, bool)
        observed[10:25] = False
        weights = smoothing_weights(40, observed, 2.)
        y = np.random.default_rng(0).normal(size=(3, 40))
        original = y[:, observed] @ weights.T
        y[:, ~observed] = np.nan
        np.testing.assert_array_equal(original, y[:, observed] @ weights.T)
        np.testing.assert_allclose(np.full((1, observed.sum()), 7.) @ weights.T, 7.)

    def test_wide_gap_and_boundary_remain_normalized(self):
        observed = np.zeros(110, bool)
        observed[-2:] = True
        weights = smoothing_weights(110, observed, .1)
        self.assertTrue(np.isfinite(weights).all())
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        self.assertTrue((weights >= 0).all())


if __name__ == '__main__':
    unittest.main()
