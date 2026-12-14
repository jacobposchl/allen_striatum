from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.experiments.reconstruction.cross_session_stretch_averages import average_response, nearest_units, window_descriptor


def test_average_hz_before_shape_and_ignore_missing():
    response = np.array([[[0., 10.], [0., 2.], [999., 999.]]])
    np.testing.assert_allclose(average_response(response, np.array([[True, True, False]])), [[0, 6]])


def test_trajectory_gaps_stay_in_their_blocks():
    cfg = SimpleNamespace(window_trials=8, trajectory_blocks=2, minimum_valid_trials=6, minimum_valid_per_block=3)
    values = np.arange(8, dtype=float)[None, :, None]
    valid = np.array([[True, False, True, True, True, True, False, True]])
    blocks, good = window_descriptor(values, valid, cfg)
    np.testing.assert_allclose(blocks.ravel(), [5/3, 16/3])
    assert good[0]


def test_one_best_stretch_per_neuron_and_session_filter():
    frame = pd.DataFrame({'session': ['A', 'B', 'B', 'B'], 'unit_id': [1, 1, 1, 2]})
    selected = nearest_units(frame, np.array([1., .7, .9, .8]), frame.session.ne('A'), 2)
    np.testing.assert_array_equal(selected, [2, 3])
