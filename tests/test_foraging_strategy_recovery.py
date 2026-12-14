"""Positive control using the official toolkit's closed-loop baited-task simulator."""
import unittest
import numpy as np
from omegaconf import OmegaConf
from aind_dynamic_foraging_models.glm_hmm import make_buckets, predictive_log_probs, state_posteriors
from aind_dynamic_foraging_models.glm_hmm.recovery.parameter_recovery import simulate
from src.experiments.responses.foraging_strategy_models import fit_hmms, hmm_model


class SwitchingRecovery(unittest.TestCase):
    def test_known_switching_predicts_better_and_recovers_states(self):
        cfg = OmegaConf.load('src/configs/foraging_strategy.yaml')
        side = np.zeros((2, 11))
        side[0, [0, 5]], side[1, [0, 5]] = [3, 1.5], [-1.5, -2.5]
        engage = np.zeros((2, 11))
        engage[:, -1] = [4., 1.]
        truth = dict(initial_probs=[.5, .5], transition_matrix=[[.97, .03], [.04, .96]],
                     emissions=dict(side_weights=side, engage_weights=engage))
        sessions, paths = simulate('hurdle', truth, [600, 600, 400, 400], np.random.default_rng(71))
        fits, _ = fit_hmms(sessions[:2], cfg, 71)
        buckets = make_buckets(sessions[2:], cfg.history_lags)
        scores = {}
        for count, fit in fits.items():
            model = hmm_model(count, cfg.history_lags)
            probabilities = predictive_log_probs(model, fit.params, buckets)
            scores[count] = -np.concatenate([probabilities[i][np.arange(len(c)), c]
                                             for i, (c, _) in enumerate(sessions[2:])]).mean()
        model = hmm_model(2, cfg.history_lags)
        posterior = state_posteriors(model, fits[2].params, buckets)
        decoded = np.concatenate([posterior[i]['filtered'].argmax(axis=1) for i in range(2)])
        actual = np.concatenate(paths[2:])
        accuracy = max(np.mean(decoded == actual), np.mean(1 - decoded == actual))
        self.assertGreater(scores[1] - scores[2], .05)
        self.assertGreater(accuracy, .8)


if __name__ == '__main__':
    unittest.main()
