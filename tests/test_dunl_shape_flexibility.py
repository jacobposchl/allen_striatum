import numpy as np
from src.experiments.responses.dunl_shape_flexibility import shape_variability


def test_pairwise_variability_and_adjacent_changes():
    x=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,1.]])
    unit=np.array([0,0,1,1])
    result=shape_variability(x,np.ones(4,bool),unit,(np.array([0,2]),np.array([1,3])),2)
    np.testing.assert_allclose(result[:,0],[2,0])
    np.testing.assert_allclose(result[:,1],[2,0])


def test_unresolved_trials_do_not_create_variability():
    x=np.array([[1.,0.],[1.,0.],[0.,0.]])
    result=shape_variability(x,np.array([1,1,0],bool),np.zeros(3,int),
                             (np.array([0,1]),np.array([1,2])),1)
    np.testing.assert_allclose(result[0,:2],0)
