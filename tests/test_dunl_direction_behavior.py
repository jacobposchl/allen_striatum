import numpy as np
from omegaconf import OmegaConf
from src.experiments.responses.dunl_direction_behavior import (
    FEATURES, orthogonal_basis, partial_test, cross_validated_scores,
)


def test_basis_removes_duplicate_columns():
    x = np.arange(40, dtype=float)
    basis = orthogonal_basis(np.column_stack([np.ones(40), x, x]))
    assert basis.shape == (40, 2)
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)


def test_partial_test_detects_signal_and_conditions_on_nuisance():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(120, 1))
    nuisance = np.column_stack([np.ones(120), rng.normal(size=120)])
    y = 2 * x[:, 0] + nuisance[:, 1] + rng.normal(scale=.2, size=120)
    permutations = np.column_stack([np.arange(120)] + [rng.permutation(120) for _ in range(199)])
    effect, p = partial_test(y, x, nuisance, permutations)
    assert effect > .95 and p == .005
    effect, p = partial_test(y, x, np.column_stack([nuisance, x]), permutations)
    assert np.isnan(effect) and np.isnan(p)


def test_block_cv_predicts_known_signal():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(150, len(FEATURES)))
    y = 4 * x[:, 0] + rng.normal(scale=.1, size=150)
    config = OmegaConf.create(dict(cv_repeats=2, ridge_alpha=5.))
    scores = cross_validated_scores(x, y, np.arange(150), config, rng)
    assert scores['All'] > .9
    assert scores['Task'] > .9
    assert scores['Without Task'] < .1
