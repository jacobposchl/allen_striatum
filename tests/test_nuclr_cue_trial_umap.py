"""Check cue boundaries and independence of trial-batched NuCLR inference."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import unittest
import torch

from src.experiments.tuning.nuclr_cue_trial_umap import cue_window_counts, encode_trials
from src.models.nuclr import NuCLR


def test_cue_window_counts_use_source_clock_and_half_open_phases():
    units = pd.DataFrame({'source_unit_row': [0, 1], 'global_unit_id': ['a', 'b']})
    trials = pd.DataFrame({'goCue_start_time': [10., 20.]})
    # Source origin is 1000 s. Cue and stop boundaries must enter the correct phase.
    spikes = np.array([1009.49, 1009.5, 1009.99, 1010., 1012.99, 1013.,
                       1019.5, 1020., 1023.])
    recording = SimpleNamespace(
        units=units, info={'clock': {'origin_s': 1000.}},
        intervals=lambda _: np.array([[1000., 1050.]]),
        spikes=lambda row: spikes if row == 0 else np.array([]),
    )
    counts, pre_bins = cue_window_counts(recording, units, trials, .5, 3., .02)
    assert counts.shape == (2, 2, 175) and pre_bins == 25
    np.testing.assert_array_equal(counts[:, 0, :pre_bins].sum(-1), [2, 1])
    np.testing.assert_array_equal(counts[:, 0, pre_bins:].sum(-1), [2, 1])
    assert not counts[:, 1].any()
    recording.intervals = lambda _: np.array([[1010., 1050.]])
    with unittest.TestCase().assertRaisesRegex(ValueError, 'pre-opto support'):
        cue_window_counts(recording, units, trials, .5, 3., .02)


def test_trial_embeddings_are_independent_of_inference_batch_size():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = NuCLR(time_bins=175, bins_per_latent=5, dim=8, heads=2, dropout=0).eval()
    counts = np.random.default_rng(0).poisson(.5, size=(3, 4, 175)).astype(np.uint16)
    singles = encode_trials(model, counts, 1, 'cpu')
    batched = encode_trials(model, counts, 3, 'cpu')
    assert batched.shape == (3, 4, 8)
    np.testing.assert_allclose(singles, batched, atol=2e-5, rtol=2e-5)
    assert not np.allclose(batched[0], batched[1])


if __name__ == "__main__":
    test_cue_window_counts_use_source_clock_and_half_open_phases()
    test_trial_embeddings_are_independent_of_inference_batch_size()
    print("Passed cue boundaries, support checks, and trial-batch independence.")
