"""Verify direct Pearson equivalence, equal trial weights, and event specificity."""
import numpy as np
from src.experiments.tuning.bout_event_correlations import (
    average_bouts, event_signals, rolling_correlations,
)


def test_matches_direct_weighted_pearson_with_multiple_bouts():
    rng = np.random.default_rng(42)
    trial_bouts = np.array([1, 2, 1, 3, 1, 1, 2, 1])
    mapping = np.repeat(np.arange(len(trial_bouts)), trial_bouts)
    x = rng.uniform(size=(len(mapping), 35, 2))
    y = rng.poisson(2, size=(len(mapping), 35)).astype(float)
    ym = average_bouts(y.mean(axis=1), mapping, trial_bouts)[:, None]
    y2 = average_bouts((y ** 2).mean(axis=1), mapping, trial_bouts)[:, None]
    xy = average_bouts((y[..., None] * x).mean(axis=1), mapping, trial_bouts)[:, None]
    xm = average_bouts(x.mean(axis=1), mapping, trial_bouts)
    x2 = average_bouts((x ** 2).mean(axis=1), mapping, trial_bouts)
    result, bounds = rolling_correlations(ym, y2, xy, xm, x2, 4, 2)
    assert bounds[3] == (1, 5)  # 2 preceding + current + 1 following
    for rank, (lower, upper) in enumerate(bounds):
        selected = (mapping >= lower) & (mapping < upper)
        weights = np.repeat(1 / trial_bouts[mapping[selected]], 35)
        yy = y[selected].ravel()
        for event in range(2):
            xx = x[selected, :, event].ravel()
            dx = xx - np.average(xx, weights=weights)
            dy = yy - np.average(yy, weights=weights)
            expected = np.sum(weights * dx * dy) / np.sqrt(
                np.sum(weights * dx ** 2) * np.sum(weights * dy ** 2))
            np.testing.assert_allclose(result[0, rank, event], expected, atol=1e-12)


def test_event_locking_suppression_and_constant_activity():
    times = np.arange(-.45, 3, .1)
    anchors = np.arange(30) * 10 + 2
    samples = anchors[:, None] + times
    on = event_signals(samples, anchors, .1)
    off = event_signals(samples, anchors + np.linspace(.6, 1.6, 30), .1)
    x = np.stack([on, off], axis=-1)
    y = np.stack([on, off, 2 - on, np.ones_like(on)], axis=-1)
    ym, y2 = y.mean(axis=1), (y ** 2).mean(axis=1)
    xy = (y[..., None] * x[:, :, None, :]).mean(axis=1)
    result, bounds = rolling_correlations(ym, y2, xy, x.mean(axis=1), (x ** 2).mean(axis=1), 20, 10)
    np.testing.assert_allclose(result[0, :, 0], 1, atol=1e-12)
    np.testing.assert_allclose(result[1, :, 1], 1, atol=1e-12)
    np.testing.assert_allclose(result[2, :, 0], -1, atol=1e-12)
    assert np.isnan(result[3]).all()
    assert bounds[10] == (0, 20)
    assert bounds[0] == (0, 10)
    assert np.all(result[0, :, 1] < .1)


if __name__ == '__main__':
    test_matches_direct_weighted_pearson_with_multiple_bouts()
    test_event_locking_suppression_and_constant_activity()
    print('Both correlation tests passed.')
