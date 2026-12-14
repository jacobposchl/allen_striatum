"""Identity mapping, hidden-input isolation, and learned-code geometry gradients."""
import unittest

import torch
from omegaconf import OmegaConf

from src.models.learned_neuron_trial_reconstruction import LearnedNeuronTrialReconstruction
from src.experiments.reconstruction.pooled_data import response_masks
from src.training.pooled_geometry import geometry_losses, masked_error


class LearnedNeuronTrialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        torch.set_num_threads(1)
        config = dict(model=dict(dim=16, heads=4, bins_per_latent=5, dropout=0, use_bout_events=True),
                      sampling=dict(duration=.4, bin_size=.02))
        self.model = LearnedNeuronTrialReconstruction(6, config, state_dim=8, hidden_dim=16, temporal_width=4).eval()
        self.indices = torch.tensor([4, 1, 5, 0])
        self.counts = torch.poisson(torch.full((5, 4, 20), .3))
        self.baseline = torch.ones(5, 4)
        self.scale = torch.full((4,), 5.)
        self.events = torch.zeros(5, 2, 20)
        self.events[:, 0, 3] = 1
        self.hidden = response_masks((5, 4, 4), .35, 1, 7)
        self.target = (self.counts.reshape(5, 4, 4, 5).sum(-1) / .1 - self.baseline[..., None]) / self.scale[None, :, None]

    def forward_model(self, counts):
        return self.model(counts, self.baseline, self.scale, self.events, self.hidden, self.indices, .02)

    def test_static_identity_is_independent_of_trial_activity(self):
        _, identities, _ = self.forward_model(self.counts)
        _, changed, _ = self.forward_model(self.counts * 4)
        torch.testing.assert_close(identities, changed, atol=0, rtol=0)
        self.assertEqual(self.model.neuron_codes.weight.shape, (6, 16))
        self.assertFalse(hasattr(self.model.backbone, 'projector'))
        self.assertFalse(hasattr(self.model, 'static_head'))

    def test_hidden_counts_do_not_change_predictions_or_states(self):
        first = self.forward_model(self.counts)
        altered = self.counts.clone()
        altered[self.hidden.repeat_interleave(5, -1)] += 1000
        second = self.forward_model(altered)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_permuting_units_and_lookup_indices_preserves_trial_state(self):
        prediction, identities, states = self.forward_model(self.counts)
        order = torch.tensor([2, 0, 3, 1])
        other, codes, trial = self.model(self.counts[:, order], self.baseline[:, order], self.scale[order],
            self.events, self.hidden[:, order], self.indices[order], .02)
        torch.testing.assert_close(codes, identities[order])
        torch.testing.assert_close(trial, states, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(other, prediction[:, order], atol=1e-6, rtol=1e-5)

    def test_reconstruction_gradient_reaches_used_neuron_rows_and_encoder(self):
        prediction, _, _ = self.forward_model(self.counts)
        masked_error(prediction, self.target, self.hidden).backward()
        grad = self.model.neuron_codes.weight.grad
        self.assertGreater(grad[self.indices].norm().item(), 0)
        self.assertEqual(grad[[2, 3]].abs().max().item(), 0)
        self.assertGreater(self.model.backbone.read_in.weight.grad.norm().item(), 0)

    def test_both_geometry_paths_update_the_intended_embeddings(self):
        _, identities, states = self.forward_model(self.counts)
        cfg = OmegaConf.create(dict(margin=1., min_harm_gap=0.))
        trial, neuron, ts, ns, th, nh = geometry_losses(self.model, identities, states, self.target,
            self.hidden, torch.arange(4), torch.ones(5), cfg)
        self.assertGreater(ts['geometry_triplets'], 0)
        self.assertGreater(ns['geometry_triplets'], 0)
        self.assertFalse(th.requires_grad or nh.requires_grad)
        (trial + neuron).backward()
        self.assertGreater(self.model.neuron_codes.weight.grad.norm().item(), 0)
        self.assertGreater(self.model.state_head[2].weight.grad.norm().item(), 0)
        self.assertIsNone(self.model.decoder[0].weight.grad)

    def test_repulsion_reaches_both_latent_spaces(self):
        _, identities, states = self.forward_model(self.counts)
        cfg = OmegaConf.create(dict(margin=1., min_harm_gap=1e9,
                                    repulsion=dict(weight=1., margin=2., min_harm=0.)))
        trial, neuron, ts, ns, _, _ = geometry_losses(self.model, identities, states, self.target,
            self.hidden, torch.arange(4), torch.ones(5), cfg)
        for loss, stats, parameter in [(trial, ts, self.model.state_head[2].weight),
                                       (neuron, ns, self.model.neuron_codes.weight)]:
            self.assertGreater(stats['geometry_repulsion_active_pairs'], 0)
            self.assertEqual(stats['geometry_triplets'], 0)
            gradient = torch.autograd.grad(loss, parameter, retain_graph=True)[0]
            self.assertGreater(gradient.norm().item(), 0)
        (trial + neuron).backward()
        self.assertIsNone(self.model.decoder[0].weight.grad)


if __name__ == '__main__':
    unittest.main()
