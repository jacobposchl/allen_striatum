"""Check causal value updates, temporal separation, and expectation tests."""
from types import SimpleNamespace
import numpy as np

from src.experiments.tuning.value_learning_behavior import trajectory
from src.experiments.tuning.value_learning_neural import blocked_splits, omnibus_test, encoding_predictions


def test_event_alignments_and_fifty_ms_edges():
    import pandas as pd
    from omegaconf import OmegaConf
    from src.experiments.tuning.value_outcome_learning import analysis_anchors, edges_for
    trials = pd.DataFrame(dict(goCue_start_time=[10., 20.], choice_time=[10.3, 20.5],
                               outcome_time=[10.301, 20.499]))
    cfg = OmegaConf.create(dict(pre_anchor='go_cue', post_anchor='choice'))
    before, after = analysis_anchors(trials, cfg)
    np.testing.assert_array_equal(before, [10., 20.])
    np.testing.assert_array_equal(after, [10.3, 20.5])
    pre_edges, post_edges = edges_for([-1., 0.], .05), edges_for([0., 1.], .05)
    assert len(pre_edges) == len(post_edges) == 21
    np.testing.assert_allclose(np.diff(pre_edges), .05)
    np.testing.assert_allclose(np.diff(post_edges), .05)
    # Include a spike exactly at the choice lick; exclude the +1 s endpoint.
    spikes = np.array([10.3, 10.32, 10.9, 11.3])
    counts = np.diff(np.searchsorted(spikes, after.iloc[0]+post_edges, side='left'))
    assert counts.sum() == 3 and counts[0] == 2
    old_before, old_after = analysis_anchors(trials, OmegaConf.create({}))
    np.testing.assert_array_equal(old_before, [10.3, 20.499])
    np.testing.assert_array_equal(old_after, trials.outcome_time)


def test_values_do_not_see_current_or_future_outcomes():
    choices = np.array([0., 1., 0., 2., 1., 0.])
    rewards = np.array([1., 0., 1., 0., 0., 1.])
    usable = np.ones(6, bool)
    parameters = np.array([.3, .2, .9, 3., .1, 1.])
    original = trajectory(parameters, choices, rewards, usable, .5)
    changed = rewards.copy()
    changed[2:] = 1-changed[2:]
    alternative = trajectory(parameters, choices, changed, usable, .5)
    np.testing.assert_allclose(original[:3, :3], alternative[:3, :3])
    np.testing.assert_allclose(original[3, :2], original[3, 4:])
    usable[2] = False
    reset = trajectory(parameters, choices, rewards, usable, .5)
    np.testing.assert_allclose(reset[3, :2], .5)


def test_blocked_splits_purge_neighbors_and_cover_every_trial():
    cfg = SimpleNamespace(folds=5, block_trials=10, purge_trials=2)
    stored = np.arange(100, 340)
    tested = []
    for train, test in blocked_splits(stored, cfg):
        assert abs(stored[train, None]-stored[test][None, :]).min() > 2
        tested.extend(test)
    np.testing.assert_array_equal(sorted(tested), np.arange(len(stored)))


def test_expectation_signal_detected_beyond_outcome():
    rng = np.random.default_rng(12)
    n = 300
    reward = rng.integers(2, size=n)
    q = rng.uniform(.1, .9, n)
    response = (reward-q)[:, None]*np.linspace(.5, 2, 10)+rng.normal(0, .2, (n, 10))
    base = np.column_stack([np.ones(n), reward])
    cfg = SimpleNamespace(null_samples=1999, folds=5, block_trials=10, purge_trials=2, ridge_penalty=10.)
    partial, p = omnibus_test(response, base, q, np.arange(n)//10, cfg, rng)
    assert partial > .5 and p < .01
    splits = list(blocked_splits(np.arange(n), cfg))
    pred = encoding_predictions({'reward': base, 'rpe': np.column_stack([np.ones(n), reward-q])}, response, splits, cfg)
    assert np.sum((response-pred['rpe'])**2) < np.sum((response-pred['reward'])**2)
