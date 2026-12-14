"""Mask leakage, shared codes, and both reconstruction-aware geometry paths."""
import unittest
import copy
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.models.nuclr import NuCLR
from src.models.pooled_trial_reconstruction import PooledTrialReconstruction
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.pooled_evaluate import pooled_features
from src.training.pooled_geometry import geometry_losses, masked_error, substitution_harm
from src.experiments.reconstruction.pooled_train import batches, restore_training_state


class PooledReconstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)
        config = dict(model=dict(dim=16, heads=4, bins_per_latent=5, dropout=0, use_bout_events=True),
                      sampling=dict(duration=.4, bin_size=.02))
        backbone = NuCLR(time_bins=20, dim=16, heads=4, bins_per_latent=5, dropout=0, use_bout_events=True)
        self.model = PooledTrialReconstruction(dict(config=config, model=backbone.state_dict()),
                                               state_dim=8, hidden_dim=16, temporal_width=4).eval()
        self.counts = torch.poisson(torch.full((4, 5, 20), .3))
        self.baseline = torch.ones(4, 5)
        self.scale = torch.ones(5) * 5
        self.events = torch.zeros(4, 2, 20)
        self.events[:, 0, 3] = 1
        self.hidden = response_masks((4, 5, 4), .35, 1, 7)
        self.pool = torch.randn(5, 16)
        self.target = self.counts.reshape(4, 5, 4, 5).sum(-1) / .1
        self.target = (self.target - self.baseline[..., None]) / self.scale[None, :, None]

    def forward_model(self, counts):
        return self.model(counts, self.baseline, self.scale, self.events, self.hidden, self.pool, .02)

    def test_hidden_spikes_cannot_change_prediction_or_latents(self):
        first = self.forward_model(self.counts)
        altered = self.counts.clone()
        altered[self.hidden.repeat_interleave(5, -1)] += 1000
        second = self.forward_model(altered)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)

    def test_epoch_batches_include_every_trial_once_even_with_short_tail(self):
        records = {'first': {'trials': list(range(17))}, 'second': {'trials': list(range(26))}}
        work = batches(records, 8, np.random.default_rng(4))
        for key, record in records.items():
            rows = [r.numpy() for k, r in work if k == key]
            np.testing.assert_array_equal(np.sort(np.concatenate(rows)), np.arange(len(record['trials'])))
            self.assertGreaterEqual(min(map(len, rows)), 3)

    def test_resume_restores_optimizer_moments_and_next_random_update(self):
        model = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(4, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        values = torch.randn(5, 4)

        def step(net, opt):
            opt.zero_grad()
            net(values).square().mean().backward()
            opt.step()

        step(model, optimizer)
        saved = dict(model=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                     torch_rng_state=torch.get_rng_state(), cuda_rng_states=[])
        step(model, optimizer)
        restored = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(4, 2))
        resumed_optimizer = torch.optim.AdamW(restored.parameters(), lr=.1)
        restore_training_state(restored, resumed_optimizer, saved)
        self.assertEqual(resumed_optimizer.param_groups[0]['lr'], .01)
        step(restored, resumed_optimizer)
        for name, expected in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], expected, atol=0, rtol=0)
        self.assertEqual(next(iter(resumed_optimizer.state.values()))['step'].item(), 2)

    def test_resume_cache_preserves_targets_weights_and_trial_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / 'cache').mkdir()
            directory = output / 'recordings' / 'example'
            directory.mkdir(parents=True)
            pd.DataFrame(dict(id=range(5))).to_csv(directory / 'units.csv', index=False)
            pd.DataFrame(dict(stored_trial_index=[2, 4, 5, 9],
                              condition=['left_reward'] * 3 + ['right_omission'])).to_csv(directory / 'trials.csv', index=False)
            np.savez(output / 'cache' / 'example.npz', counts=self.counts.numpy().astype(np.uint16),
                     baseline_hz=self.baseline.numpy(), scale_hz=self.scale.numpy(), events=self.events.numpy())
            cfg = OmegaConf.create(dict(data=dict(recordings=[dict(date='example')],
                                                   bin_size_s=.02, response_bin_s=.1)))
            record = load_cached(cfg, output)['example']
            torch.testing.assert_close(record['targets'], self.target, atol=0, rtol=0)
            torch.testing.assert_close(record['counts'], self.counts, atol=0, rtol=0)
            torch.testing.assert_close(record['weights'], torch.tensor([2/3, 2/3, 2/3, 2.]))
            self.assertEqual(record['trials'].stored_trial_index.tolist(), [2, 4, 5, 9])

    def test_shared_pool_has_no_per_neuron_parameters_and_is_batch_independent(self):
        record = dict(counts=self.counts, baseline=self.baseline, scale=self.scale, events=self.events,
                      units=list(range(5)), trials=list(range(4)))
        cfg = OmegaConf.create(dict(device='cpu', evaluation_batch_size=1, data=dict(bin_size_s=.02)))
        small = pooled_features(self.model, record, self.hidden, cfg)
        cfg.evaluation_batch_size = 4
        large = pooled_features(self.model, record, self.hidden, cfg)
        torch.testing.assert_close(small, large, atol=1e-6, rtol=1e-5)
        altered = self.counts.clone()
        altered[self.hidden.repeat_interleave(5, -1)] += 1000
        changed = pooled_features(self.model, dict(record, counts=altered), self.hidden, cfg)
        torch.testing.assert_close(large, changed)
        self.assertFalse(any(isinstance(m, torch.nn.Embedding) for m in self.model.modules()))
        other = self.model.predict(self.model.static_codes(large), torch.randn(3, 8))
        self.assertEqual(other.shape, (3, 5, 4))

    def test_population_permutation_preserves_trial_code(self):
        prediction, identity, states, _ = self.forward_model(self.counts)
        order = torch.tensor([3, 1, 4, 0, 2])
        other, _, new_states, _ = self.model(self.counts[:, order], self.baseline[:, order],
            self.scale[order], self.events, self.hidden[:, order], self.pool[order], .02)
        torch.testing.assert_close(states, new_states, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(prediction[:, order], other, atol=1e-6, rtol=1e-5)

    def test_both_geometry_losses_reach_their_codes_without_teacher_gradients(self):
        _, identity, states, _ = self.forward_model(self.counts)
        cfg = OmegaConf.create(dict(margin=1., min_harm_gap=0.))
        tl, nl, ts, ns, th, nh = geometry_losses(self.model, identity, states, self.target,
            self.hidden, torch.arange(5), torch.ones(4), cfg)
        self.assertGreater(ts['geometry_triplets'], 0)
        self.assertGreater(ns['geometry_triplets'], 0)
        self.assertFalse(th.requires_grad or nh.requires_grad)
        (tl + nl).backward()
        self.assertGreater(self.model.state_head[2].weight.grad.norm().item(), 0)
        self.assertGreater(self.model.static_head[1].weight.grad.norm().item(), 0)
        self.assertIsNone(self.model.decoder[0].weight.grad)

    def test_substitution_harm_matches_direct_neuron_and_trial_swaps(self):
        prediction, identity, states, _ = self.forward_model(self.counts)
        trial, neuron = substitution_harm(self.model, identity, states, self.target, self.hidden,
                                          torch.arange(5), torch.ones(4))
        for scores, codes, kind in [(trial, states, 'trial'), (neuron, identity, 'neuron')]:
            direct = torch.empty(len(codes), len(codes))
            for a in range(len(codes)):
                for b in range(len(codes)):
                    if kind == 'trial':
                        value = self.model.predict(identity, states[b:b + 1])
                        direct[a, b] = masked_error(value, self.target[a:a + 1], self.hidden[a:a + 1])
                    else:
                        value = self.model.predict(identity[b:b + 1], states)
                        direct[a, b] = masked_error(value, self.target[:, a:a + 1], self.hidden[:, a:a + 1])
            expected = direct - direct.diagonal()[:, None]
            torch.testing.assert_close(scores, (expected + expected.T) / 2, atol=1e-6, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
