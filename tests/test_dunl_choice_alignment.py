import numpy as np
from omegaconf import OmegaConf
from src.experiments.responses.dunl_choice_alignment import event_counts, predict_templates


def test_counts_use_half_open_bins():
    result = event_counts(np.array([0., .5, 1., 1.5, 2.]), np.array([0., 1.]), np.array([0., .5, 1.]))
    np.testing.assert_array_equal(result, [[1, 1], [1, 1]])


def test_predictions_identify_the_generating_event():
    rng = np.random.default_rng(17)
    cfg = OmegaConf.create(dict(prediction_window_s=[0., 1.], smoothing_s=.05,
                                bin_size_s=.05, cv_repeats=2, rate_floor_hz=.1))
    cues = 10 * np.arange(100, dtype=float)
    latency = rng.uniform(.1, .7, len(cues))
    edges = np.arange(-1, 2.0001, .05)
    times = (edges[:-1] + edges[1:]) / 2
    for response_locked in [False, True]:
        spikes = []
        for cue, rt in zip(cues, latency):
            spikes.extend(cue + rng.uniform(-1, 3, rng.poisson(12)))
            center = cue + (rt - .05 if response_locked else .1)
            spikes.extend(center + rng.normal(0, .05, rng.poisson(10)))
        spikes = np.sort(spikes)
        cue_counts = event_counts(spikes, cues, edges)
        response_counts = event_counts(spikes, cues + latency, edges)
        gain, repetitions = predict_templates(cue_counts, response_counts, latency, times,
                                              np.arange(100), cfg, 5)
        assert np.isfinite(gain).all() and np.all(repetitions == 2)
        assert gain.mean() > 1 if response_locked else gain.mean() < -1
