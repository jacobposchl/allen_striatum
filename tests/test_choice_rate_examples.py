"""Verify raw spike bins and observation coverage in the example heatmaps."""
import numpy as np

from src.experiments.tuning.choice_rate_examples import (
    aligned_trial_rates, condition_curves, recording_rate_trace, trailing_lick_fraction,
)


def test_half_open_bins_keep_every_single_spike_at_twenty_hz():
    edges = np.linspace(-2, 3, 101)
    cue = 10.
    # One spike on every left edge; the right endpoint is excluded.
    spikes = cue + edges
    rates = aligned_trial_rates(spikes, np.array([cue]), edges, np.array([[0., 20.]]))
    np.testing.assert_array_equal(rates, np.full((1, 100), 20.))
    assert rates.sum() * .05 == 100


def test_missing_coverage_is_distinct_from_zero_spikes():
    edges = np.array([0., .05, .1, .15])
    rates = aligned_trial_rates(np.array([.05]), np.array([0.]), edges,
                           np.array([[0., .1]]))
    np.testing.assert_allclose(rates[0, :2], [0., 20.])
    assert np.isnan(rates[0, 2])


def test_choice_window_bins_recover_known_trial_target():
    edges = np.linspace(-2, 3, 101)
    events = np.array([10., 20.])
    spikes = np.array([9.4, 9.6, 10., 10.9, 11.1, 19.6, 20.9])
    rates = aligned_trial_rates(spikes, events, edges, np.array([[0., 30.]]))
    centers = (edges[:-1] + edges[1:]) / 2
    target = rates[:, (centers >= -.5) & (centers < 1)].mean(axis=1)
    np.testing.assert_allclose(target, [3 / 1.5, 2 / 1.5])


def test_block_bootstrap_preserves_condition_identity_and_missing_bins():
    panels = np.tile(np.arange(4), 6)
    blocks = np.repeat(np.arange(6), 4)
    rates = np.repeat((panels + 1.)[:, None], 3, axis=1)
    rates[0, 1] = np.nan
    curves = condition_curves(rates, panels, blocks, 100, seed=42)
    for panel, (mean, low, high) in enumerate(curves):
        np.testing.assert_allclose(mean, panel + 1.)
        np.testing.assert_allclose(low, panel + 1.)
        np.testing.assert_allclose(high, panel + 1.)


def test_block_bootstrap_keeps_correlated_trials_together():
    panels = np.tile(np.arange(4), 20)
    blocks = np.repeat([0, 1], 40)
    rates = (panels + 1. + 10 * blocks)[:, None]
    curves = condition_curves(rates, panels, blocks, 200, seed=42)
    for panel, (mean, low, high) in enumerate(curves):
        np.testing.assert_allclose(mean, panel + 6.)
        np.testing.assert_allclose(low, panel + 1.)
        np.testing.assert_allclose(high, panel + 11.)


def test_recording_trace_covers_silence_and_preserves_acquisition_gaps():
    requested = np.array([[100., 106.]])
    exposure = np.array([[100., 102.], [104., 106.]])
    # The gap spike and recording-end spike must not contribute.
    spikes = np.array([100.25, 100.75, 101.25, 101.75, 103., 104.25, 104.75, 105.25, 105.75, 106.])
    trace = recording_rate_trace(spikes, requested, exposure, 1., 4.)
    np.testing.assert_allclose(trace['minutes'], np.arange(.5, 6) / 60)
    np.testing.assert_allclose(trace['rates'], [2, 2, np.nan, np.nan, 2, 2])
    assert trace['stop_minutes'] == .1
    silent = recording_rate_trace(np.array([]), requested, exposure, 1., 4.)
    np.testing.assert_allclose(silent['rates'], [0, 0, np.nan, np.nan, 0, 0])


def test_recording_trace_fifty_ms_bins_and_one_minute_mean_recover_constant_rate():
    requested = np.array([[10., 130.]])
    spikes = 10.025 + .05 * np.arange(2400)
    trace = recording_rate_trace(spikes, requested, requested, .05, 60.)
    assert len(trace['rates']) == 2400
    np.testing.assert_allclose(trace['rates'], 20.)


def test_lick_ratio_uses_elapsed_seconds_and_distinguishes_no_licks_from_one_side():
    left, right = np.array([1., 2.]), np.array([3., 4.])
    times = np.array([2., 4., 11., 12., 13., 14.])
    fraction = trailing_lick_fraction(left, right, times, 10.)
    np.testing.assert_allclose(fraction, [0, .5, 2 / 3, 1, 1, np.nan])
    # Future licks cannot affect an earlier window.
    extended = trailing_lick_fraction(np.r_[left, 30.], np.r_[right, 40.], times, 10.)
    np.testing.assert_allclose(extended, fraction)
