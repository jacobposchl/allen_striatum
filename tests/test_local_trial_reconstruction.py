"""Neuron correspondence, information paths, geometry targets, and trial coverage."""
import unittest

import numpy as np
import torch

from src.experiments.reconstruction.local_train import session_batches
from src.experiments.reconstruction.quality import unit_metrics
from src.models.local_trial_reconstruction import LocalTrialReconstruction
from src.models.population_forecast import poisson_nll
from src.training.population_geometry import swap_ranking_loss
from src.training.local_reconstruction_geometry import population_swap_harm, local_swap_harm, local_ranking_loss


class LocalTrialTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.model = LocalTrialReconstruction(time_bins=20, bins_per_latent=5, dim=16, heads=4,
                                              dropout=0, state_dim=8, local_dim=4, local_token_dim=3).eval()
        self.counts = torch.poisson(torch.full((4, 3, 20), .4))
        self.identities = torch.nn.functional.normalize(torch.randn(1, 3, 16), dim=-1).expand(4, -1, -1)
        self.mask = torch.ones(4, 3, dtype=torch.bool)

    def test_population_permutation_and_padding_preserve_real_outputs(self):
        state, local, rates, features = self.model(self.counts, self.identities, self.mask)
        order = [2, 0, 1]
        other = self.model(self.counts[:, order], self.identities[:, order], self.mask)
        torch.testing.assert_close(state, other[0])
        for value, permuted in zip([local, rates, features], other[1:]):
            torch.testing.assert_close(value[:, order], permuted)
        counts = torch.cat([self.counts, torch.full((4, 1, 20), float('nan'))], 1)
        identity = torch.cat([self.identities, torch.full((4, 1, 16), float('nan'))], 1)
        mask = torch.cat([self.mask, torch.zeros(4, 1, dtype=torch.bool)], 1)
        other = self.model(counts, identity, mask)
        torch.testing.assert_close(state, other[0])
        for value, padded in zip([local, rates, features], other[1:]):
            torch.testing.assert_close(value, padded[:, :3])

    def test_local_features_cannot_receive_other_neurons_activity(self):
        state, features = self.model.encode_components(self.counts, self.identities, self.mask)
        altered = self.counts.clone()
        altered[:, 1:] += 3
        changed_state, changed_features = self.model.encode_components(altered, self.identities, self.mask)
        torch.testing.assert_close(features[:, 0], changed_features[:, 0])
        self.assertGreater((state - changed_state).abs().max().item(), 1e-5)
        context = state[:, None].expand(-1, 3, -1)
        changed_context = changed_state[:, None].expand(-1, 3, -1)
        local = self.model.condition_local(features, self.identities, context)
        conditioned = self.model.condition_local(features, self.identities, changed_context)
        self.assertGreater((local - conditioned).abs().max().item(), 1e-5)

    def test_identity_frozen_and_both_encoder_paths_train(self):
        identity = self.identities.clone().requires_grad_()
        _, _, rates, _ = self.model(self.counts, identity, self.mask)
        poisson_nll(rates, self.counts).mean().backward()
        self.assertIsNone(identity.grad)
        for parameter in [self.model.state_encoder[1].weight, self.model.local_readout[1].weight,
                          self.model.local_encoder[2].weight, self.model.decoder[0].weight]:
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_both_swap_costs_match_independent_direct_computation(self):
        states, local, _, features = self.model(self.counts, self.identities, self.mask)
        global_harm = population_swap_harm(self.model, self.identities, states, features, self.counts, 2)
        neuron_harm = local_swap_harm(self.model, self.identities, states, local, self.counts, 2)
        global_scores, local_scores = torch.empty(4, 4), torch.empty(3, 4, 4)
        for query in range(4):
            for donor in range(4):
                identity = self.identities[query]
                context = states[donor].expand(3, -1)
                changed_local = self.model.condition_local(features[query], identity, context)
                rate = self.model.decode(identity, context, changed_local)
                global_scores[query, donor] = poisson_nll(rate, self.counts[query]).mean()
                rate = self.model.decode(identity, states[query].expand(3, -1), local[donor])
                local_scores[:, query, donor] = poisson_nll(rate, self.counts[query]).mean(-1)
        difference = global_scores - global_scores.diagonal()[:, None]
        torch.testing.assert_close(global_harm, (difference + difference.T) / 2, atol=1e-6, rtol=1e-4)
        difference = local_scores - local_scores.diagonal(dim1=-2, dim2=-1)[..., None]
        torch.testing.assert_close(neuron_harm, (difference + difference.transpose(-1, -2)) / 2, atol=1e-6, rtol=1e-4)
        self.assertFalse(global_harm.requires_grad or neuron_harm.requires_grad)
        torch.testing.assert_close(global_harm.diagonal(), torch.zeros(4))
        torch.testing.assert_close(neuron_harm.diagonal(dim1=-2, dim2=-1), torch.zeros(3, 4))

    def test_local_ranking_matches_separate_neuron_losses(self):
        codes = torch.randn(5, 3, 4, requires_grad=True)
        harm = torch.cdist(torch.randn(3, 5, 6), torch.randn(3, 5, 6))
        actual, stats = local_ranking_loss(codes, harm, margin=.3, min_harm_gap=.01)
        expected = torch.stack([swap_ranking_loss(codes[:, unit], harm[unit], .3, .01)[0] for unit in range(3)]).mean()
        torch.testing.assert_close(actual, expected)
        self.assertGreater(stats['geometry_triplets'], 0)
        empty, stats = local_ranking_loss(codes, torch.zeros(3, 5, 5))
        self.assertEqual(empty.item(), 0)
        empty.backward()
        self.assertTrue(torch.isfinite(codes.grad).all())

    def test_geometry_gradients_reach_encoders_not_teacher_decoder(self):
        state, local, _, features = self.model(self.counts, self.identities, self.mask)
        global_harm = population_swap_harm(self.model, self.identities, state, features, self.counts)
        neuron_harm = local_swap_harm(self.model, self.identities, state, local, self.counts)
        global_loss, _ = swap_ranking_loss(state, global_harm, margin=1, min_harm_gap=0)
        local_loss, _ = local_ranking_loss(local, neuron_harm, margin=1, min_harm_gap=0)
        (global_loss + local_loss).backward()
        self.assertGreater(self.model.state_encoder[1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.local_encoder[2].weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.model.decoder[0].weight.grad)

    def test_batching_covers_every_trial_once_including_small_tails(self):
        sizes = dict(a=9, b=19, c=17, d=3)
        records = {key: dict(counts=np.zeros(size)) for key, size in sizes.items()}
        batches = session_batches(records, 8, np.random.default_rng(3))
        for key, size in sizes.items():
            observed = np.concatenate([ids for session, ids in batches if session == key])
            np.testing.assert_array_equal(np.sort(observed), np.arange(size))
        self.assertTrue(all(len(ids) >= 3 for _, ids in batches))

    def test_quality_separates_exact_reconstruction_from_average_only(self):
        counts = np.random.default_rng(2).poisson(2, (30, 4, 100)).astype(float) + 1
        perfect = unit_metrics(counts, counts, .02)
        for name in ['psth_r2', 'trial_rate_r2', 'full_r2_vs_empirical_psth', 'trial_deviation_r2', 'trial_shape_r2']:
            np.testing.assert_allclose(perfect[name], 1, atol=1e-12)
        template = np.broadcast_to(counts.mean(0), counts.shape).copy()
        average_only = unit_metrics(counts, template, .02)
        np.testing.assert_allclose(average_only.trial_deviation_r2, 0, atol=1e-12)
        np.testing.assert_allclose(average_only.trial_shape_r2, 0, atol=1e-12)
        self.assertTrue(average_only.trial_rate_r.isna().all())


if __name__ == '__main__':
    unittest.main()
