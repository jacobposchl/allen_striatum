import numpy as np
import pandas as pd

from src.experiments.reconstruction.reconstructed_shape_groups import average_by_neuron, balanced_weights


def test_fit_weights_balance_neurons_without_upweighting_small_sessions():
    frame=pd.DataFrame({'session':['A','A','A','B'], 'neuron_index':[0,0,1,2]})
    weights=balanced_weights(frame)
    np.testing.assert_allclose(weights,[1/6,1/6,1/3,1/3])


def test_repeated_windows_do_not_multiply_neuron_weight():
    frame=pd.DataFrame(dict(group=[1,1,1,2],neuron_index=[0,0,1,0],session=['A']*4,
                            animal=['mouse']*4,unit_id=[10,10,11,10],cell_type=['D1']*4,region=['CP']*4))
    units,means=average_by_neuron(frame,{'observed':np.array([[1.,2.],[3.,4.],[10.,20.],[6.,8.]])})
    np.testing.assert_allclose(means['observed'],[[2,3],[10,20],[6,8]])
    np.testing.assert_allclose(units.neuron_window_fraction,[2/3,1,1/3])
