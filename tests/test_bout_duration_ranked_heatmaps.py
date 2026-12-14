"""Validate group-only held-out effects and comparable heatmap normalization."""
from types import SimpleNamespace
import numpy as np
import pandas as pd

from src.experiments.tuning.bout_duration_ranked_heatmaps import duration_group_cv, shared_zscore


def test_categorical_shape_effect_and_training_only_cutoffs():
    rng = np.random.default_rng(27)
    n = 400
    duration = rng.uniform(0, 3, n)
    groups = np.searchsorted([1., 2.], duration)
    curves = np.exp(-((np.arange(35)[None, :]-np.array([9, 17, 25])[:, None])/4)**2)
    counts = rng.poisson(2+18*curves[groups])
    trials = pd.DataFrame(dict(duration_s=duration, onset_s=np.arange(n)*6.,
                               onset_from_cue_s=rng.uniform(0, .5, n),
                               choice_side=rng.integers(0, 2, n), stored_trial_index=np.arange(n)))
    cfg = SimpleNamespace(dependence_block_trials=10, folds=5, window_s=[-.5, 3.])
    gain, folds = duration_group_cv(counts, trials, cfg, 5)
    assert gain > .25
    assert sum(f['test_trials'] for f in folds) == n
    for f in folds:
        train = (np.arange(n)//10) % 5 != f['fold']
        np.testing.assert_allclose([f['lower_cutoff_s'], f['upper_cutoff_s']],
                                   np.quantile(duration[train], [1/3, 2/3]))


def test_shared_zscore_keeps_group_differences_and_missing_panels():
    rng = np.random.default_rng(1)
    profiles = rng.uniform(0, 2, (4, 3, 2, 35))
    profiles[:, 2] += 4
    profiles[1, 0] = np.nan
    z = shared_zscore(profiles)
    assert np.isnan(z[1, 0]).all()
    np.testing.assert_allclose(np.nanmean(z, axis=(0, 1, 3)), 0, atol=1e-12)
    np.testing.assert_allclose(np.nanstd(z, axis=(0, 1, 3)), 1, atol=1e-12)
    assert (np.nanmean(z[:, 2], axis=(0, 2)) > np.nanmean(z[:, 0], axis=(0, 2))).all()
