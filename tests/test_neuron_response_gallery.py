"""Check averaging boundaries and separation of display smoothing from scoring."""
import unittest

import numpy as np

from src.experiments.reconstruction.neuron_response_gallery import centered_trial_mean, masked_neuron_errors


class NeuronResponseGalleryTests(unittest.TestCase):
    def test_centered_window_keeps_each_trial_and_truncates_edges(self):
        values=np.array([0., 1., 2., 8., 10., 11.])[:,None,None]
        expected=np.array([1., 2.75, 4.2, 6.4, 7.75, 29/3])
        np.testing.assert_allclose(centered_trial_mean(values).ravel(),expected)
        self.assertEqual(centered_trial_mean(values).shape,values.shape)

    def test_averaging_short_condition_does_not_pad_other_conditions(self):
        values=np.array([[2.,4.],[6.,8.]])
        np.testing.assert_allclose(centered_trial_mean(values),[[4.,6.],[4.,6.]])
        np.testing.assert_allclose(centered_trial_mean(values,1),values)
        with self.assertRaises(ValueError): centered_trial_mean(values,4)

    def test_hidden_scores_ignore_visible_errors_and_undefined_reference(self):
        observed=np.array([[[0.,1.],[0.,0.]],[[2.,3.],[0.,0.]]])
        predicted=observed.copy();predicted[:,:,0]+=1;predicted[:,:,1]+=100
        reference=np.zeros((1,2,2));hidden=np.zeros_like(observed,dtype=bool);hidden[:,:,0]=True
        mse,relative=masked_neuron_errors(observed,predicted,reference,hidden)
        np.testing.assert_allclose(mse,[1,1]);self.assertAlmostEqual(relative[0],.5)
        self.assertTrue(np.isnan(relative[1]))

    def test_reference_prediction_has_relative_error_one(self):
        observed=np.arange(24.,dtype=float).reshape(3,2,4)
        reference=np.ones((1,2,4))
        _,relative=masked_neuron_errors(observed,reference,reference,np.ones_like(observed,dtype=bool))
        np.testing.assert_allclose(relative,1)


if __name__=='__main__': unittest.main()
