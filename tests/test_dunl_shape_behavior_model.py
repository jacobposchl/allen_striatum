"""Check full-curve tests against confounding, and blocked prediction against held-out signal."""
import unittest
import numpy as np
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.experiments.responses.dunl_shape_behavior_model import (
    FEATURES, local_permutations, partial_curve_test, cross_validate, choose_alpha, ridge_prediction,
)


class ShapeBehaviorTests(unittest.TestCase):
    def test_nested_selection_matches_direct_predictions(self):
        rng = np.random.default_rng(63)
        x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 9))
        train, test = np.arange(40) < 30, np.arange(40) >= 30
        alphas = [1., 10., 100., 1000.]
        losses = [np.sum((y[test]-ridge_prediction(x, y, train, test, a))**2) for a in alphas]
        self.assertEqual(choose_alpha(x, y, [(train, test)], alphas), alphas[np.argmin(losses)])

    def test_residual_permutation_matches_explicit_calculation(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(size=(40, 3)), rng.normal(size=(40, 7))
        permutations = local_permutations(np.arange(40), rng.random((40, 99)), 20)
        effect, p = partial_curve_test(y, x, [2], permutations)
        nuisance = np.column_stack([np.ones(40), x[:, :2]])
        residual_y = y-nuisance@np.linalg.lstsq(nuisance, y, rcond=None)[0]
        residual_x = x[:, 2]-nuisance@np.linalg.lstsq(nuisance, x[:, 2], rcond=None)[0]
        q = residual_x/np.linalg.norm(residual_x)
        stats = np.array([np.sum((q@residual_y[perm])**2) for perm in permutations])
        self.assertAlmostEqual(effect, stats[0]/np.sum(residual_y**2))
        self.assertAlmostEqual(p, (1+np.sum(stats[1:] >= stats[0]-1e-12))/100)
        self.assertTrue(np.all(permutations//20 == np.arange(40)[None]//20))

    def test_conditional_test_removes_shared_nuisance_signal(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(100, 2))
        x[:, 1] += 3*x[:, 0]
        noise = rng.normal(size=(100, 8))*.2
        nuisance = np.column_stack([np.ones(100), x])
        noise -= nuisance@np.linalg.lstsq(nuisance, noise, rcond=None)[0]
        y = x[:, :1]@rng.normal(size=(1, 8))+noise
        perms = local_permutations(np.arange(100), rng.random((100, 199)), 20)
        effect, p = partial_curve_test(y, x, [1], perms)
        self.assertLess(effect, 1e-20)
        self.assertGreater(p, .95)
        y += x[:, 1:]@np.ones((1, 8))
        _, p = partial_curve_test(y, x, [1], perms)
        self.assertEqual(p, .005)

    def test_blocked_prediction_finds_planted_choice_signal(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(150, len(FEATURES)))
        y = x[:, FEATURES.index('side'), None]@rng.normal(size=(1, 15))
        y += .2*rng.normal(size=y.shape)
        cfg = OmegaConf.create(dict(cv_block_trials=5, cv_folds=5, cv_repeats=3, ridge_alpha=3.))
        with threadpool_limits(limits=2):
            result = cross_validate(y, x, np.arange(150), rng.random((31, 3)), cfg)
        self.assertGreater(result['cv_behavior_gain'], .8)
        self.assertGreater(result['cv_unique_Choice'], .8)
        self.assertLess(abs(result['cv_unique_Outcome']), .03)


if __name__ == '__main__':
    unittest.main()
