"""Check that family discovery cannot use validation responses or latent values."""
import unittest

import numpy as np
import pandas as pd

from src.experiments.reconstruction.family_reproducibility import context_curves, fit_families, match_centers


class FamilyReproducibilityTests(unittest.TestCase):
    def test_hidden_trial_values_cannot_change_discovered_templates(self):
        rng = np.random.default_rng(8)
        data = dict(states=rng.normal(size=(40, 3)), prediction=rng.normal(size=(40, 8, 10)),
                    trials=pd.DataFrame({'onset_s': np.arange(40) * 10}))
        training = np.arange(30)
        _, curves = context_curves(data, training, 3, 42, n_init=3)
        templates = fit_families(curves, 4, 42, n_init=3)
        data['states'][30:] += 1000
        data['prediction'][30:] += 1000
        _, changed = context_curves(data, training, 3, 42, n_init=3)
        np.testing.assert_allclose(curves, changed, rtol=0, atol=0)
        np.testing.assert_allclose(templates, fit_families(changed, 4, 42, n_init=3), rtol=0, atol=0)

    def test_pairing_preserves_amplitude_distinctions(self):
        centers = np.array([[0., 1., 0.], [0., 3., 0.], [1., 0., 1.]])
        permuted = centers[[1, 2, 0]]
        first, second = match_centers(centers, permuted)
        np.testing.assert_array_equal(centers[first], permuted[second])


if __name__ == '__main__':
    unittest.main()
