"""Check fixed reference, rolling support, suppression, and neuron scaling."""
import numpy as np
from src.experiments.tuning.condition_bout_response_change import CONDITIONS, response_change


def test_fixed_reference_preserves_sustained_changes():
    labels = np.tile(CONDITIONS,30)
    curves = np.zeros((120,1,2))
    curves[labels==CONDITIONS[1]] = 100
    indices = np.flatnonzero(labels==CONDITIONS[0])
    curves[indices[20:],0] = [3,4]
    raw,scaled,scale = response_change(curves,labels,5,20)
    np.testing.assert_allclose(raw[indices[22:28],0],np.sqrt(12.5))
    # The centered window at trial 20 contains two changed trials out of five.
    np.testing.assert_allclose(raw[indices[19],0],np.sqrt(2.0))
    assert raw[indices[10],0]==0
    constant = np.flatnonzero(labels==CONDITIONS[1])
    assert np.all(raw[constant[2:-2],0]==0)
    assert np.isnan(raw[indices[:2]]).all() and np.isnan(raw[indices[-2:]]).all()
    np.testing.assert_allclose(scaled[indices[22]],raw[indices[22]]/scale)


def test_early_overlap_silence_and_scale_invariance():
    labels = np.repeat(CONDITIONS,30)
    curves = np.zeros((120,2,2))
    for c in range(4):
        curves[c*30+10:c*30+20,0] = [-3,-4]
    raw,scaled,scale = response_change(curves,labels,5,20)
    # The first-20 reference is [-1.5,-2], including the second ten trials.
    np.testing.assert_allclose(raw[2,0],np.sqrt(3.125))
    assert scale[1]==0 and scaled[2,1]==0
    _,rescaled,_ = response_change(curves*7,labels,5,20)
    np.testing.assert_allclose(scaled,rescaled,equal_nan=True)
    inverted,_,_ = response_change(-curves,labels,5,20)
    np.testing.assert_allclose(raw,inverted,equal_nan=True)


if __name__ == '__main__':
    test_fixed_reference_preserves_sustained_changes()
    test_early_overlap_silence_and_scale_invariance()
    print('Fixed-reference response-change checks passed.')
