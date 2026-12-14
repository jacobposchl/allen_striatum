"""Checks that condition means and sparse conditions do not inflate trial variability."""
import numpy as np
from src.experiments.responses.dunl_contrastive_group_profiles import conditional_fano


def test_fano_removes_condition_mean_differences():
    counts = np.array([[2., 4.], [2., 4.], [100., 40.], [100., 40.]])
    np.testing.assert_allclose(conditional_fano(counts, np.array([0, 0, 1, 1])), 0)


def test_fano_singleton_conditions_do_not_estimate_variance():
    counts = np.array([[1.], [3.], [100.]])
    np.testing.assert_allclose(conditional_fano(counts, np.array([0, 0, 1])), 1)
    assert np.isnan(conditional_fano(counts, np.arange(3))).all()
    assert np.isnan(conditional_fano(np.zeros((3, 1)), np.zeros(3))).all()
