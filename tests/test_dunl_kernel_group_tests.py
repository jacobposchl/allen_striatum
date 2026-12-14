import unittest

import numpy as np

from src.experiments.responses.dunl_kernel_group_tests import outcome_recording


class OutcomeKernelTests(unittest.TestCase):
    def test_stratum_imbalance_does_not_create_effect(self):
        strata = np.repeat([0, 1], 20)
        reward = np.r_[np.ones(16), np.zeros(4), np.ones(4), np.zeros(16)].astype(bool)
        amplitudes = np.tile(np.r_[np.tile([[.9, .1]], (20, 1)),
                                      np.tile([[.1, .9]], (20, 1))][None], (3, 1, 1))
        effect, pos, neg, eligible, used = outcome_recording(amplitudes, reward, strata, 199, np.random.default_rng(0))
        np.testing.assert_allclose(effect, 0, atol=1e-12)
        np.testing.assert_allclose(pos, neg)
        self.assertTrue(eligible.all() and used.all())

    def test_planted_effect_and_shared_trials(self):
        reward = np.tile([True, False], 20)
        base = np.column_stack([np.where(reward, .8, .2), np.where(reward, .2, .8)])
        amplitudes = np.tile(base[None], (5, 1, 1))
        result = outcome_recording(amplitudes, reward, np.repeat([0, 1], 20), 499, np.random.default_rng(3))
        np.testing.assert_allclose(result[0][0], [.6, -.6])
        p = (1+np.sum(np.abs(result[0][1:, 0]) >= .6-1e-12))/500
        self.assertLess(p, .01)
        single = outcome_recording(amplitudes[:1], reward, np.repeat([0, 1], 20), 499, np.random.default_rng(3))
        np.testing.assert_allclose(result[0], single[0])


if __name__ == '__main__':
    unittest.main()
