"""Explicit separation follows reconstruction harm without updating its teacher."""
import unittest

import torch
from omegaconf import OmegaConf

from src.training.pooled_geometry import reconstruction_geometry_loss, substitution_repulsion_loss
from src.training.population_geometry import swap_ranking_loss


class SubstitutionRepulsionTests(unittest.TestCase):
    def test_gradient_separates_harmful_pair_without_teacher_gradient(self):
        codes = torch.tensor([[1., 0.], [1., .2]], requires_grad=True)
        harm = torch.tensor([[0., .2], [.2, 0.]], requires_grad=True)
        before = torch.dist(torch.nn.functional.normalize(codes, dim=-1)[0],
                            torch.nn.functional.normalize(codes, dim=-1)[1])
        loss, stats = substitution_repulsion_loss(codes, harm, 1., .01)
        loss.backward()
        updated = torch.nn.functional.normalize(codes.detach() - .05 * codes.grad, dim=-1)
        self.assertGreater(torch.dist(updated[0], updated[1]).item(), before.item())
        self.assertIsNone(harm.grad)
        self.assertEqual(stats['geometry_repulsion_pairs'], 1)
        self.assertEqual(stats['geometry_repulsion_active_pairs'], 1)

    def test_safe_pairs_and_already_separated_pairs_are_not_pushed(self):
        for harm_value, codes_value in [(-.1, [[1., 0.], [1., .2]]),
                                        (.01, [[1., 0.], [1., .2]]),
                                        (.2, [[1., 0.], [-1., 0.]])]:
            with self.subTest(harm=harm_value, codes=codes_value):
                codes = torch.tensor(codes_value, requires_grad=True)
                harm = torch.tensor([[0., harm_value], [harm_value, 0.]])
                loss, stats = substitution_repulsion_loss(codes, harm, 1., .01)
                loss.backward()
                self.assertEqual(loss.item(), 0.)
                self.assertEqual(codes.grad.abs().sum().item(), 0.)
                self.assertEqual(stats['geometry_repulsion_active_pairs'], 0)

    def test_repulsion_cannot_be_satisfied_by_scaling_latent_norms(self):
        codes = torch.tensor([[1., 0.], [1., .2]])
        harm = torch.tensor([[0., .2], [.2, 0.]])
        original, _ = substitution_repulsion_loss(codes, harm, 1., .01)
        scaled, _ = substitution_repulsion_loss(codes * torch.tensor([[3.], [17.]]), harm, 1., .01)
        torch.testing.assert_close(original, scaled)

    def test_singleton_and_collapsed_codes_have_finite_losses_and_gradients(self):
        for count in (1, 3):
            codes = torch.zeros(count, 4, requires_grad=True)
            loss, _ = substitution_repulsion_loss(codes, torch.ones(count, count), 1., .01)
            loss.backward()
            self.assertTrue(torch.isfinite(loss).all())
            self.assertTrue(torch.isfinite(codes.grad).all())

    def test_legacy_configs_reproduce_original_ranking_and_new_configs_add_repulsion(self):
        codes = torch.tensor([[1., 0.], [1., .2], [0., 1.]])
        harm = torch.tensor([[0., .2, .3], [.2, 0., .4], [.3, .4, 0.]])
        cfg = OmegaConf.create(dict(margin=.1, min_harm_gap=.001))
        expected, _ = swap_ranking_loss(codes, harm, cfg.margin, cfg.min_harm_gap)
        original, _ = reconstruction_geometry_loss(codes, harm, cfg)
        torch.testing.assert_close(original, expected)
        cfg.repulsion = dict(weight=2., margin=1., min_harm=.01)
        combined, stats = reconstruction_geometry_loss(codes, harm, cfg)
        extra, _ = substitution_repulsion_loss(codes, harm, 1., .01)
        torch.testing.assert_close(combined, expected + 2 * extra)
        self.assertGreater(stats['geometry_repulsion_pairs'], 0)


if __name__ == '__main__':
    unittest.main()
