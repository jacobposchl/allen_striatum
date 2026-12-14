"""Check interpretable angles, silence, scale invariance, and display-range ties."""
import numpy as np

from src.experiments.tuning.cue_bout_preference_angle import preference_angle, angle_ranges


def test_angles_and_silence():
    rates = np.array([[10., 0.], [10., 10.], [0., 10.], [0., 0.], [np.nan, 5.]])
    angles = preference_angle(rates)
    np.testing.assert_allclose(angles[:3], [0, 45, 90])
    assert np.isnan(angles[3:]).all()
    np.testing.assert_allclose(preference_angle(rates*np.arange(1, 6)[:, None]), angles, equal_nan=True)


def test_ranges_share_cutoffs_and_keep_ties_together():
    angles = np.array([0., 10., 20., 30., 40., 50., np.nan])
    groups, cutoffs = angle_ranges(angles)
    np.testing.assert_allclose(cutoffs, [50/3, 100/3])
    np.testing.assert_array_equal(groups, [0, 0, 1, 1, 2, 2, -1])
    tied, _ = angle_ranges(np.array([0., 0., 0., 0., 90., 90.]))
    assert len(np.unique(tied[:4])) == len(np.unique(tied[4:])) == 1


if __name__ == '__main__':
    test_angles_and_silence()
    test_ranges_share_cutoffs_and_keep_ties_together()
    print('Preference-angle checks passed.')
