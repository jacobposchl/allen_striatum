import numpy as np
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
from src.experiments.responses.shape_next_choice import blocked_splits, evaluate, loss
from src.experiments.responses.shape_next_choice_data import temporal_features, replay_rewards


def test_history_and_target_do_not_overlap_across_folds():
    rows = np.delete(np.arange(300), [32, 69, 155])
    scored = []
    for train, test in blocked_splits(rows, 5, 25, 6, np.random.default_rng(1)):
        scored.extend(test)
        train_support = set((rows[train, None] + np.arange(-5, 2)).ravel())
        test_support = set((rows[test, None] + np.arange(-5, 2)).ravel())
        assert not train_support.intersection(test_support)
    np.testing.assert_array_equal(np.sort(scored), np.arange(len(rows)))


def test_shape_removes_rate_and_amplitude_and_handles_silent_units():
    counts = np.random.default_rng(1).poisson(2, (8, 3, 110))
    a, _ = temporal_features(counts, 20)
    b, _ = temporal_features(3 * counts + 7, 20)
    np.testing.assert_allclose(a, b, atol=1e-12)
    zero, _ = temporal_features(np.zeros((2, 3, 110)), 20)
    assert not zero.any()


def test_baiting_preserves_unchosen_rewards_and_no_response():
    p = np.full((4, 2), .5)
    random = np.array([[.1, .1], [.9, .9], [.9, .9], [.9, .9]])
    rewards, bait = replay_rewards(np.array([0, 2, 1, 1]), p, random)
    np.testing.assert_array_equal(rewards[:, 0], [1, 0, 1, 0])
    np.testing.assert_array_equal(bait[2], [0, 1])


def test_nested_prediction_recovers_shape_signal():
    rng = np.random.default_rng(41)
    shape = rng.normal(size=(350, 6))
    y = (shape[:, 0] + .15 * rng.normal(size=350) > 0).astype(int)
    behavior, rate = rng.normal(size=(350, 2)), rng.normal(size=(350, 2))
    cfg = OmegaConf.create(dict(shape_dimensions=[6], regularization_c=[.1, 1.],
        cv_repeats=1, outer_folds=5, inner_folds=3, cv_block_trials=25, history_lags=5))
    with threadpool_limits(limits=2):
        result, _ = evaluate(behavior, rate, shape, np.arange(350), y, cfg, 41)
    gain = loss(result.target_right.to_numpy(), result.rate.to_numpy()) - loss(
        result.target_right.to_numpy(), result['shape'].to_numpy())
    assert gain.mean() > .3
