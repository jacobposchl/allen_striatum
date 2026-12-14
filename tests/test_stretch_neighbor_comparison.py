import numpy as np

from src.experiments.reconstruction.stretch_neighbor_comparison import best_distinct_neurons, normalize


def test_best_stretch_per_neuron_and_exclusions():
    scores = np.array([.99, .8, .7, .9, .6])
    neuron = np.array([0, 0, 1, 1, 2])
    selected = best_distinct_neurons(scores, np.array([False, True, True, True, True]), neuron, 2)
    np.testing.assert_array_equal(selected, [3, 1])


def test_shape_similarity_removes_offset_and_positive_amplitude():
    curve = np.array([1., 5., 2., -1.])
    np.testing.assert_allclose(normalize(curve, center=True), normalize(3*curve+20, center=True))
    other = np.array([2., 1., 4., 0.])
    np.testing.assert_allclose(normalize(curve, center=True) @ normalize(other, center=True), np.corrcoef(curve,other)[0,1])


def test_average_then_normalize_is_not_average_normalized_trials():
    trials = np.array([[0.,10.,0.],[2.,0.,2.]])
    correct = normalize(trials.mean(0),center=True)
    wrong = normalize(normalize(trials,center=True).mean(0))
    assert not np.allclose(correct, wrong)
