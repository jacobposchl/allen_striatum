"""Check weighted PLS against an independent implementation and grouped splits."""
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from src.experiments.tuning.metadata_directions import (
    group_weights, pls_directions, score_curves, splits, statistics,
)


def test_covariance_pls_matches_replicated_sample_sklearn():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(120, 12)) @ rng.normal(size=(12, 12))
    repeats = rng.integers(1, 4, size=len(x))
    for outputs in (1, 3):
        y = x @ rng.normal(size=(12, outputs)) + rng.normal(size=(len(x), outputs))
        stats = statistics(x, y, repeats)
        rotations, loadings = pls_directions(stats, 6)
        scaled = (x - stats['x_mean']) / stats['x_scale']
        for count in (1, 3, 6):
            ref = PLSRegression(n_components=count, scale=False, tol=1e-13, max_iter=10000)
            ref.fit(np.repeat(scaled, repeats, axis=0), np.repeat(y, repeats, axis=0))
            actual = scaled @ rotations[:, :count] @ loadings[:, :count].T + stats['y_mean']
            np.testing.assert_allclose(actual, ref.predict(scaled), atol=2e-6, rtol=2e-6)
        scores = scaled @ rotations
        covariance = scores.T @ (repeats[:, None] * scores)
        np.testing.assert_allclose(covariance, np.diag(np.diag(covariance)), atol=1e-8)


def test_splits_preserve_neurons_and_purge_trial_blocks():
    unit, trial = np.meshgrid(np.arange(60), np.arange(30))
    frame = pd.DataFrame({'unit_id': unit.ravel(), 'stored_trial_index': trial.ravel(),
                          'cue_time_s': trial.ravel() * 10.,
                          'region': np.where(unit.ravel() % 2, 'ACB', 'CP'),
                          'cell_type': np.asarray(['D1', 'D2', 'Unlabeled'])[unit.ravel() % 3]})
    for kind, key in [('neuron', 'unit_id'), ('trial', 'stored_trial_index')]:
        covered = np.zeros(len(frame), dtype=int)
        for train, test in splits(frame, np.arange(len(frame)), kind, 5, 27, 10.):
            assert not set(frame.iloc[train][key]) & set(frame.iloc[test][key])
            covered[test] += 1
            if kind == 'trial':
                low, high = frame.iloc[test].cue_time_s.min(), frame.iloc[test].cue_time_s.max()
                times = frame.iloc[train].cue_time_s
                assert ((times < low - 10) | (times > high + 10)).all()
        np.testing.assert_array_equal(covered, 1)


def test_group_weighted_r2_has_correct_perfect_and_mean_baselines():
    groups = np.repeat(np.arange(20), np.arange(1, 21))
    y = groups[:, None].astype(float)
    weights = group_weights(groups)
    np.testing.assert_allclose(np.bincount(groups, weights=weights), 1)
    prediction = np.stack([np.full_like(y, 9.5), y], axis=1)
    r2, low, high = score_curves(y, prediction, weights, groups, 100, 27)
    np.testing.assert_allclose(r2, [0, 1], atol=1e-12)
    assert low[1] == high[1] == 1


if __name__ == '__main__':
    test_covariance_pls_matches_replicated_sample_sklearn()
    test_splits_preserve_neurons_and_purge_trial_blocks()
    test_group_weighted_r2_has_correct_perfect_and_mean_baselines()
    print('Passed weighted PLS equivalence, orthogonal scores, grouped/purged folds, and R² checks.')
