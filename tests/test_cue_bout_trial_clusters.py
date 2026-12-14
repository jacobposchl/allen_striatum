"""Check shape rather than amplitude clustering and non-informative trials."""
import numpy as np

from src.experiments.tuning.cue_bout_trial_clusters import cluster_trial_shapes


def test_amplitude_invariance_and_two_distinct_shapes():
    rates = np.vstack([np.tile([10., 1.], (12, 1)), np.tile([1., 10.], (12, 1))])
    fit = cluster_trial_shapes(rates, maximum_clusters=4, minimum_cluster_size=5)
    scaled = cluster_trial_shapes(rates*np.arange(1, 25)[:, None], 4, 5)
    np.testing.assert_allclose(fit['similarity'], scaled['similarity'], atol=1e-14)
    assert fit['labels'].max() == 2
    assert len(np.unique(fit['labels'][:12])) == len(np.unique(fit['labels'][12:])) == 1
    assert fit['labels'][0] != fit['labels'][-1]
    assert fit['silhouette'] > .99
    np.testing.assert_array_equal(np.sort(fit['order']), np.arange(24))


def test_identical_shapes_are_not_forced_into_multiple_clusters():
    fit = cluster_trial_shapes(np.tile([3., 4.], (12, 1)), 4, 3)
    np.testing.assert_array_equal(fit['labels'], 1)
    assert np.isnan(fit['silhouette'])


def test_silent_trials_require_explicit_exclusion():
    try:
        cluster_trial_shapes(np.array([[1., 2.], [2., 1.], [0., 0.]]), 2, 2)
    except ValueError as error:
        assert 'Silent' in str(error)
    else:
        raise AssertionError('Silent trials must not receive invented shape similarities')


def test_small_outlier_group_does_not_force_a_partition():
    rates = np.vstack([np.tile([10., 1.], (24, 1)), [[1., 10.]]])
    fit = cluster_trial_shapes(rates, 4, 5)
    np.testing.assert_array_equal(fit['labels'], 1)
    assert not any(candidate['eligible'] for candidate in fit['candidates'])


if __name__ == '__main__':
    test_amplitude_invariance_and_two_distinct_shapes()
    test_identical_shapes_are_not_forced_into_multiple_clusters()
    test_silent_trials_require_explicit_exclusion()
    test_small_outlier_group_does_not_force_a_partition()
    print('Two-interval trial-clustering checks passed.')
