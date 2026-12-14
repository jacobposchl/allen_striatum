"""Check lag direction, gap handling, and circular-shift seams."""
from types import SimpleNamespace

import numpy as np

from src.experiments.reconstruction.temporal_joint_similarity import rolling_similarity, scan_recurrence, adjust_fdr


def test_missing_trials_do_not_compress_time():
    scores = np.ones(12)
    valid = np.ones(12, bool)
    valid[4:7] = False
    result = rolling_similarity(scores, valid, 4, 3)
    assert len(result) == 9
    assert np.isnan(result[3:6]).all()
    np.testing.assert_allclose(result[[0, 1, 6, 7, 8]], 1)


def test_positive_lag_and_no_circular_seam():
    cfg = SimpleNamespace(maximum_lag=3, window_trials=6, minimum_valid_trials=6)
    length = 30
    rng = np.random.default_rng(91)
    a = rng.normal(size=(length, 64))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.roll(a, 2, axis=0)
    valid = np.ones((1, length), bool)
    score, location = scan_recurrence((a @ b.T)[None], valid, valid, cfg)
    assert np.argmax(score[0])-cfg.maximum_lag == 2
    np.testing.assert_allclose(score[0, 5], 1, atol=1e-6)
    all_score, all_location = scan_recurrence((a @ b.T)[None], valid, valid, cfg, True)
    assert (all_location[0, 2]+2) % length <= length-cfg.window_trials
    # A signal that exists only by crossing B's circular seam is not a valid window.
    special = np.zeros((1, length, length))
    t = np.arange(6)
    special[0, t, (t+27) % length] = 1
    peak, _ = scan_recurrence(special, valid, valid, cfg, True)
    assert peak[0, 27] <= .5


def test_fdr_preserves_order_and_bounds():
    values = np.array([.001, .02, .8, .03])
    adjusted = adjust_fdr(values)
    np.testing.assert_allclose(adjusted, [.004, .04, .8, .04])
