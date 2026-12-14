"""Check bout boundaries and distinguish response-shape changes from rate gain."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

from src.experiments.tuning.choice_bout_duration import (
    bh_adjust, choice_bouts, crossvalidated_effect, nuisance_design, shape_score_test,
)


def test_bouts_follow_global_licks_and_exclude_shared_or_boundary_bouts():
    class Recording:
        info = {'origin_s': 0.}
        def events(self, name):
            return np.array([1., 1.2, 1.4, 3., 4.8, 5.2, 5.4, 9.8]) if name == 'left_lick' else np.array([])
        def intervals(self, domain):
            return np.array([[0., 10.]])
    trials = pd.DataFrame(dict(stored_trial_index=range(5), id=range(5), animal_response=0,
                               rewarded=[1, 0, 1, 0, 1], goCue_start_time=[.9, 2.9, 4.7, 5.1, 9.7],
                               choice_time=[1., 3., 4.8, 5.2, 9.8], usable=True, exclusion_reason=''))
    cfg = SimpleNamespace(bout_gap_s=.5, window_s=[-.5, 3.])
    with patch('src.experiments.tuning.choice_bout_duration.audit_trials', return_value=(trials, {})):
        result = choice_bouts(Recording(), cfg)
    np.testing.assert_allclose(result.duration_s, [.4, 0., .6, .6, 0.])
    assert result.status.tolist() == ['included', 'included', 'crosses_next_cue', 'shared_across_trials', 'incomplete_bout']
    assert not result.neural_eligible.iloc[0]


def test_normalized_profiles_remove_pure_gain():
    rng = np.random.default_rng(4)
    n = 300
    duration = rng.uniform(0, 2, n)
    counts = (1+duration[:, None])*np.linspace(1, 3, 35)[None, :]
    shape = counts/counts.sum(1, keepdims=True)
    partial, p = shape_score_test(shape, duration, np.ones((n, 1)), np.arange(n)//10, 999, rng)
    assert np.isnan(partial) and np.isnan(p)


def test_shape_signal_survives_controls_and_heldout_trials():
    rng = np.random.default_rng(19)
    n = 400
    duration = rng.uniform(0, 3, n)
    trials = pd.DataFrame(dict(onset_s=np.arange(n)*6., choice_side=rng.integers(2, size=n),
                               onset_from_cue_s=rng.uniform(0, .5, n)))
    rate = np.exp((np.log1p(duration)-.7)[:, None]*np.linspace(-1, 1, 35))
    counts = rng.poisson(10*rate)
    shape = counts/counts.sum(1, keepdims=True)
    nuisance = nuisance_design(trials, counts.sum(1))
    predictor = np.log1p(duration)
    partial, p = shape_score_test(shape, predictor, nuisance, np.arange(n)//10, 1999, rng)
    cv, folds = crossvalidated_effect(shape, predictor, nuisance, trials.onset_s.to_numpy(), 5, [-.5, 3.])
    assert partial > .1 and p < .01 and cv > .1
    assert sum(f['test_trials'] for f in folds) == n


def test_false_discovery_correction_preserves_missing_tests():
    np.testing.assert_allclose(bh_adjust([.001, .02, .8, np.nan]), [.003, .03, .8, np.nan])
