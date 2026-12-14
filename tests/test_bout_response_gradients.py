"""Check continuous reconstruction and independent-target scoring."""
import unittest
import numpy as np
from src.experiments.tuning.bout_response_gradients import reconstruction_errors, fit_gradient


class GradientTest(unittest.TestCase):
    def test_continuous_arc_and_independent_target(self):
        angle = np.linspace(-1.2, 1.2, 40)
        values = np.column_stack([np.cos(angle), np.sin(angle), np.zeros(40)])
        records = reconstruction_errors(values, values, [1, 2], [2, 3])
        errors = {(r['model'], r['complexity']): r['error'] for r in records}
        self.assertLess(errors['continuous', 2], 1e-20)
        self.assertGreater(errors['clusters', 3], .01)
        opposite = reconstruction_errors(values, -values, [1, 2], [2, 3])
        error = next(r['error'] for r in opposite if r['model'] == 'continuous' and r['complexity'] == 2)
        self.assertAlmostEqual(error, 4.)

    def test_axis_orientation_does_not_change_reconstruction(self):
        rng = np.random.default_rng(2)
        values = rng.normal(size=(20, 5))
        model, scores, evoked = fit_gradient(values, np.array([-.4, -.2, .1, .3, .5]))
        self.assertGreaterEqual(np.corrcoef(scores[:, 0], evoked)[0, 1], 0)
        np.testing.assert_allclose(model.inverse_transform(scores), values / np.linalg.norm(values, axis=1, keepdims=True), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
