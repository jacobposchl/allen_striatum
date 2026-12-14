"""Guard the sequence boundaries and causal scoring that establish a valid comparison."""
import unittest
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.experiments.responses.foraging_strategy_data import sequences
from src.experiments.responses.foraging_strategy_models import (
    fit_hmms, hmm_predict, histories, make_agent, agent_probabilities, losses,
)


def example_table():
    rng = np.random.default_rng(10)
    return pd.DataFrame(dict(recording_file=['a'] * 100, source_trial_row=np.arange(100),
                             choice=rng.integers(3, size=100), reward=rng.integers(2, size=100)))


class StrategyValidation(unittest.TestCase):
    def test_training_excludes_heldout_history_and_resets_at_gaps(self):
        table = example_table()
        train = np.ones(len(table), bool)
        train[30:40] = False
        data, indices = sequences(table, train)
        self.assertEqual([len(c) for c, _ in data], [30, 60])
        self.assertEqual(indices[1][0], 40)
        changed = table.copy()
        changed.loc[~train, ['choice', 'reward']] = [2, 0]
        np.testing.assert_array_equal(histories(table, train, 5), histories(changed, train, 5))
        np.testing.assert_array_equal(histories(table, train, 5)[40, :20], 0)

    def test_hmm_predictions_do_not_use_current_or_future_outcomes(self):
        table = example_table()
        cfg = OmegaConf.load('src/configs/foraging_strategy.yaml')
        fitted, _ = fit_hmms(sequences(table)[0], cfg, 1, state_counts=[1, 2])
        before, states = hmm_predict(fitted, table, cfg, posteriors=True)
        changed = table.copy()
        changed.loc[50:, ['choice', 'reward']] = [1, 0]
        after, changed_states = hmm_predict(fitted, changed, cfg, posteriors=True)
        np.testing.assert_allclose(before[2][:51], after[2][:51], atol=1e-12)
        np.testing.assert_allclose(states[2][0][:51], changed_states[2][0][:51], atol=1e-12)

    def test_inner_validation_predictions_cannot_see_outer_test_history(self):
        table = example_table()
        cfg = OmegaConf.load('src/configs/foraging_strategy.yaml')
        outer_train = np.ones(100, bool)
        outer_train[30:40] = False
        fitted, _ = fit_hmms(sequences(table, outer_train)[0], cfg, 2, state_counts=[1, 2])
        before, _ = hmm_predict(fitted, table, cfg, evaluation_mask=outer_train)
        changed = table.copy()
        changed.loc[~outer_train, ['choice', 'reward']] = [0, 0]
        after, _ = hmm_predict(fitted, changed, cfg, evaluation_mask=outer_train)
        np.testing.assert_allclose(before[2][outer_train], after[2][outer_train], atol=1e-12)

    def test_native_binary_adapter_pauses_learning_on_no_responses(self):
        choices = np.array([0, 2, 2, 1, 0, 2])
        rewards = np.array([1, 0, 0, 0, 1, 0])
        for kind in ['q_learning', 'loss_counting']:
            agent = make_agent(kind, 1)
            p = agent_probabilities(agent, [(choices, rewards)])[0]
            np.testing.assert_allclose(p[1], p[2])
            np.testing.assert_allclose(p[2], p[3])
            changed = choices.copy()
            changed[3:] = [0, 1, 1]
            q = agent_probabilities(agent, [(changed, rewards)])[0]
            np.testing.assert_allclose(p[:4], q[:4])

    def test_joint_likelihood_decomposes_into_response_and_side(self):
        choices = np.array([0, 1, 2])
        p = np.array([[.4, .5, .1], [.3, .2, .5], [.2, .2, .6]])
        joint, response, side = losses(p, choices)
        np.testing.assert_allclose(joint[:2], response[:2] + side[:2])
        self.assertTrue(np.isnan(side[2]))


if __name__ == '__main__':
    unittest.main()
