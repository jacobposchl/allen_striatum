"""Numerical and information-flow checks for frozen-latent diagnostics."""
import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.latent_readouts import (
    FrozenReadout, ReadoutOperator, folds, score_predictions, transform_features)
from src.experiments.reconstruction.latent_information import remove_template_gain, response_targets


class LatentReadoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(9)
        self.cfg = OmegaConf.create(dict(device='cpu', seed=8, outer_folds=3, inner_folds=2,
                                         alphas=[.0001, .01, 1.], rbf_lengths=[.5, 1.], whitening_rtol=1e-5))

    def test_transform_uses_only_fitting_features(self):
        x = self.rng.normal(size=(30, 4))
        for whiten in [False, True]:
            fit, _ = transform_features(x, np.arange(20), np.arange(20, 30), whiten)
            altered = x.copy(); altered[20:] += 100
            other, _ = transform_features(altered, np.arange(20), np.arange(20, 30), whiten)
            np.testing.assert_array_equal(fit, other)

    def test_linear_operator_matches_direct_neuron_specific_ridge(self):
        x = self.rng.normal(size=(35, 3, 4)); y = self.rng.normal(size=(35, 3, 5))
        train, test = np.arange(25), np.arange(25, 35)
        operator = ReadoutOperator(x, train, test, 'linear', False, [.01], [1.], 'cpu')
        actual = operator.predict(torch.tensor(y, dtype=torch.float32))[0].numpy()
        a, b = transform_features(x, train, test, False)
        a, b = a / 2, b / 2
        for unit in range(3):
            mean = y[train, unit].mean(0)
            weights = np.linalg.solve(a[:, unit].T @ a[:, unit] + .25 * np.eye(4), a[:, unit].T @ (y[train, unit] - mean))
            np.testing.assert_allclose(actual[:, unit], b[:, unit] @ weights + mean, atol=1e-6)

    def test_whitening_retains_small_real_direction_excludes_numeric_null(self):
        a, b = self.rng.normal(size=(2, 100))
        x = np.column_stack([a + .0001 * b, a - .0001 * b, a + self.rng.normal(size=100) * 1e-8])
        transformed, _ = transform_features(x, np.arange(100), np.arange(100), True)
        self.assertEqual(transformed.shape[1], 2)
        np.testing.assert_allclose(transformed.T @ transformed / 100, np.eye(2), atol=1e-8)

    def test_nested_readout_recovers_timing_but_not_shuffled_targets(self):
        x = self.rng.normal(size=(110, 5))
        y = (x @ self.rng.normal(size=(5, 8))).reshape(110, 2, 4)
        y += self.rng.normal(size=y.shape) * .05
        probe = FrozenReadout(x, 'linear', True, self.cfg, [(0, 4)])
        actual = probe.predict(y)
        score = score_predictions(y, actual['oof'], actual['baseline'], [(0, 4)])
        self.assertGreater(score.min(), .98)
        shuffled = y[self.rng.permutation(len(y))]
        control = probe.predict(shuffled)
        self.assertLess(score_predictions(shuffled, control['oof'], control['baseline'], [(0, 4)]).mean(), .05)

    def test_constant_features_predict_only_training_mean_for_both_readouts(self):
        y = self.rng.normal(size=(30, 2, 3))
        for kind in ['linear', 'rbf']:
            probe = FrozenReadout(np.ones((30, 4)), kind, False, self.cfg, [(0, 3)])
            result = probe.predict(y)
            np.testing.assert_allclose(result['oof'], result['baseline'], atol=1e-7)
            np.testing.assert_allclose(score_predictions(y, result['oof'], result['baseline'], [(0, 3)]), 0, atol=1e-7)

    def test_readout_test_targets_cannot_change_same_fold_predictions(self):
        x = self.rng.normal(size=(45, 4)); y = self.rng.normal(size=(45, 2, 3))
        probe = FrozenReadout(x, 'rbf', False, self.cfg, [(0, 3)])
        before = probe.predict(y)
        test = probe.outer[0][1]
        changed = y.copy(); changed[test] += 100
        after = probe.predict(changed)
        np.testing.assert_array_equal(before['oof'][test], after['oof'][test])
        np.testing.assert_array_equal(before['selected'][0], after['selected'][0])
        same_selection = probe.predict(y, selection=before)
        np.testing.assert_array_equal(before['oof'], same_selection['oof'])
        np.testing.assert_array_equal(before['fitted'], same_selection['fitted'])

    def test_nonlinear_readout_recovers_known_curved_response(self):
        x = self.rng.uniform(-2, 2, size=(100, 1))
        y = np.concatenate([x ** 2, np.sin(x)], axis=1)[:, None]
        probe = FrozenReadout(x, 'rbf', False, self.cfg, [(0, 2)])
        result = probe.predict(y)
        self.assertGreater(score_predictions(y, result['oof'], result['baseline'], [(0, 2)])[0, 0], .98)

    def test_gain_removal_preserves_time_shift_but_removes_uniform_scaling(self):
        template = np.array([[-1., 1., 2., -2.]])
        trials = np.array([.5, 1., 2.])[:, None, None] * template
        np.testing.assert_allclose(remove_template_gain(trials, template), 0, atol=1e-12)
        shifted = np.roll(trials, 1, axis=-1)
        self.assertGreater(np.linalg.norm(remove_template_gain(shifted, template)), 1.)

    def test_targets_and_fold_coverage(self):
        counts = np.arange(2 * 3 * 10).reshape(2, 3, 10)
        y = response_targets(counts, .02, .1)
        np.testing.assert_allclose(y[..., 1:].mean(-1), 0, atol=1e-12)
        np.testing.assert_allclose(y[..., 0], counts.mean(-1) / .02)
        split = folds(37, 5, 2)
        np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in split])), np.arange(37))
        self.assertTrue(all(not np.intersect1d(train, test).size for train, test in split))


if __name__ == '__main__':
    unittest.main()
