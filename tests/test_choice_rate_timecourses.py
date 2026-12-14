"""Check causal trial summaries and silent versus unobserved rate windows."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.experiments.tuning.choice_rate_timecourses import behavior_rates, sliding_rates, trial_behavior


def test_reward_window_uses_three_completed_choices_and_preserves_all_reward_windows():
    trials = pd.DataFrame(dict(
        id=np.arange(8), start_time=np.arange(8) * 10., stop_time=np.arange(8) * 10. + 5,
        animal_response=[0, 1, 2, 0, 0, 1, 1, 0], rewarded=[0, 1, 0, 1, 1, 0, 0, 0],
        auto_waterL=0, auto_waterR=0, reward_probabilityL=.1, reward_probabilityR=.7))
    result = trial_behavior(trials, 0, 80, 3)
    np.testing.assert_allclose(result.window_rewards, [np.nan, np.nan, np.nan, 2, 3, 2, 1, 0])
    np.testing.assert_allclose(result.reward_to_omission_ratio,
                               [np.nan, np.nan, np.nan, 2, np.inf, 2, .5, 0])
    assert result.loc[4, 'window_reward_fraction'] == 1
    assert not result.loc[2, 'reward_ratio_eligible']
    partial = trial_behavior(trials, 0, 72, 3)
    assert not partial.iloc[-1].reward_ratio_eligible
    assert np.isnan(partial.iloc[-1].window_rewards)
    np.testing.assert_allclose(partial.window_rewards.iloc[:-1], result.window_rewards.iloc[:-1])


def test_lick_silence_before_first_event_is_zero_and_recording_endpoint_is_excluded():
    class Recording:
        def events(self, name):
            return np.array([4., 6., 10.]) if name == 'left_lick' else np.array([])

    curves, counts = behavior_rates(Recording(), np.array([[0., 10.]]), np.arange(11.),
                                    np.arange(.5, 10), SimpleNamespace(lick_smoothing_seconds=2.))
    assert counts == {'left_licks': 2, 'right_licks': 0}
    assert curves['left_lick_hz'][0] == 0 and curves['left_lick_hz'][-1] == 0
    np.testing.assert_array_equal(curves['right_lick_hz'], np.zeros(10))


def test_rate_smoothing_truncates_endpoints_and_keeps_acquisition_gaps_missing():
    exposure = np.array([1., 1., 0., 0., 1., 1.])
    rates = sliding_rates(2 * exposure, np.arange(7.), exposure, np.arange(.5, 6), 4.)
    np.testing.assert_allclose(rates, [2, 2, np.nan, np.nan, 2, 2])
    pulse = sliding_rates(np.array([0, 0, 4, 0]), np.arange(5.), np.ones(4), np.arange(.5, 4), 2.)
    np.testing.assert_allclose(pulse, [0, 1, 2, 4 / 3])
