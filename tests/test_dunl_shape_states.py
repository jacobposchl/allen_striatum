import numpy as np
import pandas as pd
from src.experiments.responses.dunl_shape_states import normalize_shapes, adjacent_pairs, transition_matrix, occupancy, assign


def test_shape_invariance_to_positive_gain_and_offset():
    y = np.array([[1., 3., 2., 5.]])
    x, _ = normalize_shapes(np.concatenate([y, 7*y+30]))
    np.testing.assert_allclose(x[0], x[1])


def test_transitions_exclude_gaps_overlap_units_and_splits():
    meta = pd.DataFrame(dict(unit_index=[0,0,0,0,0,1,1], source_trial_row=[1,2,4,5,6,7,8],
                             goCue_start_time=[0,6,12,14,20,26,32], split=['train']*4+['test']*3))
    pairs = adjacent_pairs(meta, 5.5)
    np.testing.assert_array_equal(pairs[0], [0,5])
    np.testing.assert_array_equal(transition_matrix(np.array([0,1,0,0,0,1,1]), pairs, 2), [[0,1],[0,1]])


def test_empty_trials_are_unresolved_not_a_shape():
    shapes, norm = normalize_shapes(np.array([[0.,0.,0.], [1.,3.,2.]]))
    labels = assign(shapes, norm, np.array([0,6]), shapes[1:])
    np.testing.assert_array_equal(labels, [-1,0])
    p, n = occupancy(labels, np.array([0,0]), 1, 1)
    np.testing.assert_array_equal(p, [[1.]])
    np.testing.assert_array_equal(n, [1])
