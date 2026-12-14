"""Visible-only template selection must not depend on held-out bins."""
import unittest
import numpy as np
from src.experiments.reconstruction.response_template_transfer import nearest_templates


class TemplateMatchingTests(unittest.TestCase):
    def test_hidden_values_do_not_change_assignment_or_distance(self):
        templates = np.array([[0., 1., 2., 3.], [3., 2., 1., 0.]])
        values = np.array([[[0., 1., 99., -99.]]])
        visible = np.array([[[True, True, False, False]]])
        first = nearest_templates(values, templates, visible)
        values[..., 2:] = [1e6, 1e6]
        second = nearest_templates(values, templates, visible)
        for a, b in zip(first, second):
            np.testing.assert_allclose(a, b)
        self.assertEqual(first[0].item(), 0)

    def test_distances_equal_direct_visible_rmse(self):
        rng = np.random.default_rng(7)
        values, templates = rng.normal(size=(3, 4, 10)), rng.normal(size=(6, 10))
        visible = np.ones(values.shape, bool)
        visible[..., 1::2] = False
        labels, distances, margins = nearest_templates(values, templates, visible)
        expected = np.sqrt(np.mean((values[..., ::2, None] - templates[:, ::2].T) ** 2, axis=-2))
        np.testing.assert_array_equal(labels, expected.argmin(-1))
        np.testing.assert_allclose(distances, expected.min(-1))
        self.assertTrue(np.all((margins >= 0) & (margins <= 1)))


if __name__ == '__main__':
    unittest.main()
