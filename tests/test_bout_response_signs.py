"""Check paired response signs and trial-window selection at source timestamps."""
from types import SimpleNamespace
import numpy as np
import pandas as pd

from src.experiments.tuning.bout_response_signs import paired_block_statistics, select_trials


def test_trial_windows_use_matching_source_cue_not_csv_rounding():
    class Recording:
        info = {'origin_s': 0.}
        trials = pd.DataFrame({'goCue_start_time': [1., 5., 9.]})
        def intervals(self, domain):
            return np.array([[0., 12.]])
    trials = pd.DataFrame(dict(status='included', stored_trial_index=[0, 1, 2],
                               cue_s=[1.-1e-12, 5., 9.], onset_s=[1.2, 5.2, 9.2],
                               offset_s=[1.8, 8.95, 9.25], duration_s=[.6, 3.75, .05]))
    result = select_trials(trials, Recording(), .1)
    assert result.response_status.tolist() == ['included', 'offset_window_crosses_next_cue', 'bout_shorter_than_window']


def test_paired_statistics_resolve_sign_and_keep_zero_changes_unresolved():
    cfg = SimpleNamespace(dependence_block_trials=10, bootstrap_samples=199, null_samples=1999)
    differences = np.tile([2., -3., 0.], (300, 1))[:, :, None]
    result = paired_block_statistics(differences, np.arange(300), cfg, np.random.default_rng(12))
    for field in ['mean', 'lower', 'upper']:
        np.testing.assert_allclose(result[field].ravel(), [2., -3., 0.])
    assert (result['p'][:2] < .01).all()
    assert result['p'][2, 0] == 1
