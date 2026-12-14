import numpy as np
from src.experiments.responses.dunl_raw_reconstruction_heatmaps import rebin_counts


def test_rebin_preserves_trial_totals_for_counts_and_rates():
    counts=np.arange(220).reshape(2,110)
    expected=counts*.7+.3
    for values in [counts,expected]:
        rebinned=rebin_counts(values,5)
        assert rebinned.shape==(2,22)
        np.testing.assert_allclose(rebinned.sum(axis=1),values.sum(axis=1))
        np.testing.assert_allclose((rebinned/.25).mean(axis=1),(values/.05).mean(axis=1))
