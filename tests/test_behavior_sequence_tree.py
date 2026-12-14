import numpy as np
import pandas as pd

from src.experiments.reconstruction.behavior_sequence_data import history_table, NODES
from src.experiments.reconstruction.behavior_sequence_tree import profiles


def test_full_history_does_not_skip_invalid_or_missing_trials():
    table = pd.DataFrame(dict(animal_response=[0, 0, 1, 0, 1, 1], rewarded=[1, 0, 1, 0, 1, 0],
                              usable=[True, True, True, False, True, True], source_trial_row=[0, 1, 2, 3, 4, 6]))
    histories = history_table(table)
    assert histories.path3.iloc[2] == 'LLR'
    assert histories.path3.iloc[4] == ''
    assert histories.path2.iloc[5] == ''
    assert histories.lag2_choice.iloc[2] == -1
    assert histories.lag2_response.iloc[5] == 0


def test_profiles_are_depth_centered_and_remove_neuron_offsets():
    rng = np.random.default_rng(7)
    contexts = rng.normal(size=(14, 4))
    shared = rng.normal(size=(4, 3))
    slopes = rng.normal(size=(2, 4, 3))
    bundle = dict(model=dict(slopes=slopes, shared=shared, ymean=rng.normal(size=(2, 3))),
                  mean=rng.normal(size=4), scale=np.array([1, 2, 3, 4]))
    full, deviations = profiles(bundle, contexts)
    for depth in [1, 2, 3]:
        subset = np.array([len(node) == depth for node in NODES])
        np.testing.assert_allclose(full[:, subset].mean(1), 0, atol=1e-6)
    bundle['model']['ymean'] += 1000
    np.testing.assert_allclose(profiles(bundle, contexts)[0], full)
    np.testing.assert_allclose(full-deviations, np.broadcast_to((full-deviations)[0], full.shape), atol=1e-6)
