import numpy as np
from src.experiments.responses.dunl_shape_directions import axis_capture,fit_shared_axes,covariances


def test_axis_capture_is_scale_and_sign_invariant():
    covariance=np.array([[[9.,0.],[0.,1.]],[[90.,0.],[0.,10.]]])
    np.testing.assert_allclose(axis_capture(covariance,np.array([[1.,0.],[-1.,0.]])),.9)


def test_two_orthogonal_direction_populations_are_recovered():
    covariance=np.array([[[9.,0.],[0.,1.]]]*10+[[[1.,0.],[0.,9.]]]*10)
    axes,labels=fit_shared_axes(covariance,2,np.random.default_rng(0))
    np.testing.assert_allclose(axis_capture(covariance,axes[labels]),.9)


def test_padding_does_not_change_unit_covariance():
    points=np.array([[[0.,0.],[2.,0.],[100.,100.]]])
    covariance,center=covariances(points,np.array([[True,True,False]]))
    np.testing.assert_allclose(center,[[1.,0.]])
    np.testing.assert_allclose(covariance,[[[2.,0.],[0.,0.]]])
