"""Check period recovery and rejection of nonperiodic drift and AR noise."""
import numpy as np
from omegaconf import OmegaConf
from scipy.signal import lfilter

from src.experiments.tuning.tagged_rate_periodicity import test_series as analyze_series


def configuration():
    return OmegaConf.create(dict(bin_seconds=30, minimum_period_minutes=3,
        minimum_cycles=4, detrend_degree=2, frequency_oversampling=4,
        surrogates=499, surrogate_batch=250))


def test_known_period_with_quadratic_drift():
    cfg = configuration()
    rng = np.random.default_rng(918)
    time = np.arange(150)*.5
    noise = lfilter([1], [1, -.5], rng.normal(0, .15, len(time)))
    values = 2 + .0003*time**2 + np.sin(2*np.pi*time/7.5) + noise
    result = analyze_series(values, cfg, rng)
    assert abs(result['period_minutes'] - 7.5) < .4
    assert result['p'] <= .01
    shifted = analyze_series(values + 10 + .02*time - .0002*time**2, cfg, np.random.default_rng(31))
    np.testing.assert_allclose(result['ratios'], shifted['ratios'], atol=1e-10)


def test_constant_series_is_not_periodic():
    result = analyze_series(np.full(150, 2.), configuration(), np.random.default_rng(7))
    assert result['p'] == 1


def test_ar_noise_false_positive_sanity():
    cfg = configuration()
    rng = np.random.default_rng(816)
    pvalues = []
    for index in range(40):
        phi = [.1, .5, .85, .95][index % 4]
        values = lfilter([1], [1, -phi], rng.normal(size=650))[500:]
        result = analyze_series(values, cfg, rng)
        pvalues.append(result['p'])
    assert np.sum(np.array(pvalues) < .05) <= 6
