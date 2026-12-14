"""Fixed identity, neuron assignment, and functional geometry invariants."""
import unittest

import numpy as np
import torch

from src.experiments.reconstruction.data import session_embedding
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll
from src.models.trial_reconstruction import TrialReconstruction
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


class TrialReconstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.model = TrialReconstruction(time_bins=20, bins_per_latent=5, dim=16,
                                         heads=4, dropout=0, state_dim=8).eval()
        self.counts = torch.poisson(torch.full((4, 3, 20), .3))
        self.identities = torch.nn.functional.normalize(torch.randn(4, 3, 16), dim=-1)
        self.mask = torch.ones(4, 3, dtype=torch.bool)

    def test_identity_assignment_matters_but_population_order_does_not(self):
        state, rate = self.model(self.counts, self.identities, self.mask)
        order = [2, 0, 1]
        permuted, permuted_rate = self.model(self.counts[:, order], self.identities[:, order], self.mask)
        torch.testing.assert_close(state, permuted, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(rate[:, order], permuted_rate, atol=1e-6, rtol=1e-5)
        wrong, _ = self.model(self.counts[:, order], self.identities, self.mask)
        self.assertGreater((state - wrong).abs().max().item(), 1e-5)

    def test_padding_does_not_change_state_or_reconstruction(self):
        state, rates = self.model(self.counts, self.identities, self.mask)
        padded_counts = torch.cat([self.counts, torch.full((4, 2, 20), float('nan'))], 1)
        padded_identity = torch.cat([self.identities, torch.full((4, 2, 16), float('nan'))], 1)
        mask = torch.cat([self.mask, torch.zeros(4, 2, dtype=torch.bool)], 1)
        other, prediction = self.model(padded_counts, padded_identity, mask)
        torch.testing.assert_close(state, other, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(rates, prediction[:, :3], atol=1e-6, rtol=1e-5)

    def test_identity_stays_frozen_and_reconstruction_trains_both_paths(self):
        identity = self.identities.clone().requires_grad_()
        _, rates = self.model(self.counts, identity, self.mask)
        poisson_nll(rates, self.counts).mean().backward()
        self.assertIsNone(identity.grad)
        for param in [self.model.read_in.weight, self.model.identity_input.weight,
                      self.model.state_encoder[1].weight, self.model.decoder[0].weight]:
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_swap_harm_matches_direct_calculation_and_holds_identity_fixed(self):
        states, _ = self.model(self.counts, self.identities, self.mask)
        actual = symmetric_swap_harm(self.model.decode, self.identities, states, self.counts, self.mask, 2)
        scores = torch.empty(4, 4)
        for i in range(4):
            for j in range(4):
                rates = self.model.decode(self.identities[i], states[j].expand(3, -1))
                scores[i, j] = poisson_nll(rates, self.counts[i]).mean()
        increase = scores - scores.diagonal()[:, None]
        torch.testing.assert_close(actual, (increase + increase.T) / 2, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(actual.diagonal(), torch.zeros(4))
        self.assertFalse(actual.requires_grad)

    def test_geometry_gradient_reaches_encoder_but_not_teacher_decoder(self):
        states, _ = self.model(self.counts, self.identities, self.mask)
        harm = symmetric_swap_harm(self.model.decode, self.identities, states, self.counts, self.mask)
        loss, stats = swap_ranking_loss(states, harm, margin=1, min_harm_gap=0)
        self.assertGreater(stats['geometry_triplets'], 0)
        loss.backward()
        self.assertGreater(self.model.state_encoder[1].weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.model.decoder[0].weight.grad)

    def test_ranking_prefers_lower_harm_nearer_and_handles_ties(self):
        states = torch.tensor([[0.], [1.], [3.]], requires_grad=True)
        harm = torch.cdist(states.detach(), states.detach())
        correct, stats = swap_ranking_loss(states, harm, margin=.1, min_harm_gap=0)
        wrong, _ = swap_ranking_loss(states[[0, 2, 1]], harm, margin=.1, min_harm_gap=0)
        self.assertAlmostEqual(stats['geometry_ranking_accuracy'], 1.)
        self.assertGreater(wrong.item(), correct.item())
        tied, stats = swap_ranking_loss(states, torch.zeros(3, 3))
        self.assertEqual(stats['geometry_triplets'], 0)
        self.assertEqual(tied.item(), 0)
        tied.backward()
        self.assertTrue(torch.isfinite(states.grad).all())

    def test_session_embedding_matches_full_arithmetic_mean(self):
        encoder = PopulationForecastNuCLR(time_bins=20, bins_per_latent=5, dim=16,
                                          heads=4, dropout=0, forecast_bins=4, forecast_state_dim=8).eval()
        counts = np.random.default_rng(4).poisson(.2, (3, 80)).astype(np.float32)
        ends = np.array([20, 40, 60, 80])
        average = session_embedding(encoder, counts, ends, 3, 'cpu')
        windows = torch.as_tensor(np.stack([counts[:, end - 20:end] for end in ends]))
        expected = torch.nn.functional.normalize(encoder(windows).embedding.double().mean(0).float(), dim=-1)
        torch.testing.assert_close(average, expected)
        self.assertFalse(average.requires_grad)


if __name__ == '__main__':
    unittest.main()
