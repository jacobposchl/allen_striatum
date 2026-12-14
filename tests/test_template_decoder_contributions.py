import unittest
import numpy as np

from src.experiments.reconstruction.response_family_decoding import fitted_model
from src.experiments.reconstruction.template_decoder_contributions import (
    linear_parameters, shifted_neuron_predictions, merged_features)


class ContributionsTests(unittest.TestCase):
    def test_fast_shift_matches_actual_feature_shift_binary_and_multiclass(self):
        rng = np.random.default_rng(14)
        states = rng.integers(0, 6, (45, 4))
        x = np.eye(6)[states].reshape(45, -1)
        for classes in [2, 4]:
            y = np.arange(45) % classes
            model = fitted_model(x, y, np.arange(30), 100, False)
            w, b, labels = linear_parameters(model)
            _, fast = shifted_neuron_predictions(states[30:], w, b, labels, [4])
            for neuron in range(4):
                changed = states[30:].copy()
                changed[:, neuron] = np.roll(changed[:, neuron], 4)
                actual = model.predict(np.eye(6)[changed].reshape(15, -1))
                np.testing.assert_array_equal(fast[0, :, neuron], actual)

    def test_merging_removes_only_the_pair_distinction(self):
        states = np.arange(6).reshape(6, 1)
        features = merged_features(states, 1, 4)
        np.testing.assert_array_equal(features[1], features[4])
        self.assertEqual(len(np.unique(features, axis=0)), 5)
        np.testing.assert_array_equal(features.sum(1), np.ones(6))


if __name__ == '__main__':
    unittest.main()
