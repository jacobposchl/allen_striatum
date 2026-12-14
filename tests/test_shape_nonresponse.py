"""Guard target timing, heldout leakage, native conditional fitting, and shape recovery."""
import unittest
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from aind_dynamic_foraging_models.glm_hmm import build_inputs
from src.experiments.responses.shape_next_choice import blocked_splits, loss
from src.experiments.responses.shape_nonresponse_data import transition_selection
from src.experiments.responses.shape_nonresponse_models import toolkit_prediction, evaluate


class NonresponseValidation(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load('src/configs/shape_nonresponse.yaml')

    def test_onsets_require_current_response_and_precede_target_cue(self):
        cue = np.arange(30) * 10. + 1
        response = np.zeros(30, int)
        response[[10, 11, 20]] = 2
        trials = pd.DataFrame(dict(source_trial_row=np.arange(30), start_time=cue - 1,
            goCue_start_time=cue, stop_time=cue + 8, animal_response=response,
            rewarded=np.zeros(30), auto_waterL=np.zeros(30), auto_waterR=np.zeros(30),
            outcome_time=np.where(response < 2, cue + 1, np.nan)))
        rows, audit = transition_selection(trials, trials.source_trial_row, None, self.cfg)
        positive = rows[trials.animal_response.shift(-1).iloc[rows].to_numpy() == 2]
        np.testing.assert_array_equal(positive, [9, 19])
        self.assertNotIn(10, rows)
        trials.loc[20, 'goCue_start_time'] = cue[19] + 5.05
        rows, _ = transition_selection(trials, trials.source_trial_row, None, self.cfg)
        self.assertNotIn(19, rows)

    def test_train_and_test_label_history_support_is_disjoint(self):
        rows = np.delete(np.arange(350), [17, 69, 211])
        for train, test in blocked_splits(rows, 5, 25, 6, np.random.default_rng(1)):
            a = set((rows[train, None] + np.arange(-5, 2)).ravel())
            b = set((rows[test, None] + np.arange(-5, 2)).ravel())
            self.assertFalse(a & b)
            for inner_train, inner_test in blocked_splits(rows[train], 3, 25, 6, np.random.default_rng(2)):
                a = set((rows[train[inner_train], None] + np.arange(-5, 2)).ravel())
                b = set((rows[train[inner_test], None] + np.arange(-5, 2)).ravel())
                self.assertFalse(a & b)

    def test_native_prediction_does_not_use_test_targets(self):
        rng = np.random.default_rng(12)
        choices = rng.integers(3, size=160)
        inputs = build_inputs(choices, rng.integers(2, size=160), 5)
        train, test = np.arange(100), np.arange(110, 160)
        before = toolkit_prediction(inputs, choices, train, test, self.cfg, 12)
        changed = choices.copy()
        changed[test] = 2
        after = toolkit_prediction(inputs, changed, train, test, self.cfg, 12)
        np.testing.assert_allclose(before, after, atol=1e-12)
        self.assertTrue(np.all((before > 0) & (before < 1)))

    def test_nested_prediction_recovers_sparse_shape_signal(self):
        rng = np.random.default_rng(14)
        shape = rng.normal(size=(400, 4))
        target = (shape[:, 0] + .1 * rng.normal(size=400) > 1.1).astype(int)
        choices = np.where(target, 2, rng.integers(2, size=400))
        # Independent past histories ensure the positive control is genuinely neural.
        native = build_inputs(rng.integers(3, size=400), rng.integers(2, size=400), 5)
        data = dict(chosen=pd.DataFrame(dict(source_trial_row=np.arange(400), target_nonresponse=target,
                                             target_choice=choices)),
                    behavior=pd.DataFrame(rng.normal(size=(400, 2))), activity=rng.normal(size=(400, 2)),
                    shapes=shape, native_inputs=native)
        cfg = OmegaConf.merge(self.cfg, dict(cv_repeats=1, outer_folds=3, inner_folds=2,
                                             shape_dimensions=[4], regularization_c=[.01, 1.]))
        with threadpool_limits(limits=2):
            result, _ = evaluate(data, cfg, 14)
        gain = loss(result.target_nonresponse.to_numpy(), result.rate.to_numpy()) - loss(
            result.target_nonresponse.to_numpy(), result['shape'].to_numpy())
        self.assertGreater(gain.mean(), .15)


if __name__ == '__main__':
    unittest.main()
