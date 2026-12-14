"""Static-code identity, absence of a local bypass, and response-geometry semantics."""
import unittest

import torch

from src.models.population_forecast import poisson_nll
from src.models.static_neuron_reconstruction import StaticNeuronReconstruction
from src.training.local_reconstruction_geometry import static_code_swap_harm, local_ranking_loss


class StaticNeuronTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.model = StaticNeuronReconstruction(num_units=6, time_bins=20, bins_per_latent=5, dim=16,
                                                heads=4, dropout=0, state_dim=8, code_dim=4, response_dim=8).eval()
        self.counts = torch.poisson(torch.full((4, 3, 20), .4))
        self.identities = torch.nn.functional.normalize(torch.randn(1, 3, 16), dim=-1).expand(4, -1, -1)
        self.indices = torch.tensor([[0, 2, 5]]).expand(4, -1)
        self.mask = torch.ones(4, 3, dtype=torch.bool)

    def test_fixed_population_state_blocks_all_trial_activity_paths(self):
        counts = self.counts.clone().requires_grad_()
        common_state = torch.randn(1, 8).expand(4, -1)
        _, response, rates = self.model(counts, self.identities, self.indices, self.mask, state_override=common_state)
        for trial in range(1, 4):
            torch.testing.assert_close(rates[0], rates[trial], rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(response[0], response[trial], rtol=1e-6, atol=1e-7)
        changed = self.model(counts + 50, self.identities, self.indices, self.mask, state_override=common_state)[2]
        torch.testing.assert_close(rates, changed, rtol=0, atol=0)
        rates.sum().backward()
        self.assertIsNone(counts.grad)

    def test_codes_are_per_neuron_shared_across_trials_and_trainable(self):
        code = self.model.neuron_codes(self.indices)
        self.assertEqual(tuple(self.model.neuron_codes.weight.shape), (6, 4))
        for trial in range(1, 4):
            torch.testing.assert_close(code[0], code[trial])
        identity = self.identities.clone().requires_grad_()
        rates = self.model(self.counts, identity, self.indices, self.mask)[2]
        poisson_nll(rates, self.counts).mean().backward()
        self.assertIsNone(identity.grad)
        gradient = self.model.neuron_codes.weight.grad
        self.assertGreater(gradient[[0, 2, 5]].abs().sum().item(), 0)
        torch.testing.assert_close(gradient[[1, 3, 4]], torch.zeros(3, 4))
        self.assertGreater(self.model.state_encoder[1].weight.grad.abs().sum().item(), 0)

    def test_permutation_and_padding_preserve_neuron_assignment(self):
        state, response, rate = self.model(self.counts, self.identities, self.indices, self.mask)
        order = [2, 0, 1]
        other = self.model(self.counts[:, order], self.identities[:, order], self.indices[:, order], self.mask)
        torch.testing.assert_close(state, other[0])
        torch.testing.assert_close(response[:, order], other[1])
        torch.testing.assert_close(rate[:, order], other[2])
        x = torch.cat([self.counts, torch.full((4, 1, 20), float('nan'))], 1)
        e = torch.cat([self.identities, torch.full((4, 1, 16), float('nan'))], 1)
        ids = torch.cat([self.indices, torch.full((4, 1), -1, dtype=torch.long)], 1)
        mask = torch.cat([self.mask, torch.zeros(4, 1, dtype=torch.bool)], 1)
        other = self.model(x, e, ids, mask)
        torch.testing.assert_close(state, other[0])
        torch.testing.assert_close(response, other[1][:, :3])
        torch.testing.assert_close(rate, other[2][:, :3])

    def test_substitution_costs_hold_neuron_codes_fixed(self):
        states, responses, _ = self.model(self.counts, self.identities, self.indices, self.mask)
        codes = self.model.neuron_codes(self.indices)
        population_harm, neuron_harm = static_code_swap_harm(self.model, self.identities, codes, states, self.counts, 2)
        scores = torch.empty(3, 4, 4)
        for query in range(4):
            for donor in range(4):
                rate = self.model.decode(self.identities[query], codes[query], states[donor].expand(3, -1))
                response_rate = self.model.decode_response(self.identities[query], codes[query], responses[donor])
                torch.testing.assert_close(rate, response_rate)
                scores[:, query, donor] = poisson_nll(rate, self.counts[query]).mean(-1)
        delta = scores - scores.diagonal(dim1=-2, dim2=-1)[..., None]
        expected = (delta + delta.transpose(-1, -2)) / 2
        torch.testing.assert_close(neuron_harm, expected, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(population_harm, expected.mean(0), atol=1e-6, rtol=1e-4)
        self.assertFalse(population_harm.requires_grad or neuron_harm.requires_grad)

    def test_response_geometry_updates_static_mapping_but_not_teacher_decoder(self):
        states, response, _ = self.model(self.counts, self.identities, self.indices, self.mask)
        _, harm = static_code_swap_harm(self.model, self.identities, self.model.neuron_codes(self.indices), states, self.counts)
        loss, stats = local_ranking_loss(response, harm, margin=1, min_harm_gap=0)
        self.assertGreater(stats['geometry_triplets'], 0)
        loss.backward()
        for parameter in [self.model.neuron_codes.weight, self.model.neuron_gain.weight, self.model.state_encoder[1].weight]:
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertIsNone(self.model.baseline_decoder[0].weight.grad)
        self.assertIsNone(self.model.response_decoder[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
