"""Fixed identities, temporal isolation, and forecast-geometry gradients."""
import unittest

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.forecasting.fixed_identity_data import temporal_partitions, window_starts, make_batch
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


class FixedIdentityForecastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.cfg = OmegaConf.create(dict(device='cpu', bin_size_s=.02,
            model=dict(time_bins=50, forecast_bins=10, dim=16),
            sampling=dict(min_unit_fraction=.5),
            split=dict(train_fraction=.6, probe_fraction=.2, gap_s=1.2, blocks=10)))
        rng = np.random.default_rng(7)
        identity = rng.normal(size=(5, 16)).astype(np.float32)
        identity /= np.linalg.norm(identity, axis=1, keepdims=True)
        self.record = dict(counts=rng.poisson(.2, (5, 1000)).astype(np.uint16),
                           identities=identity, units=pd.DataFrame({'id': range(5)}),
                           partitions=temporal_partitions(1000, self.cfg))

    def test_short_recording_keeps_disjoint_complete_windows_in_all_partitions(self):
        table = self.record['partitions']
        self.assertEqual(table.block.nunique(), 1)
        occupied = []
        for partition in ['train', 'probe', 'test']:
            starts = window_starts(self.record, self.cfg, partition)
            self.assertGreater(len(starts), 0)
            bins = {int(b) for s in starts for b in range(s, s + 60)}
            for previous in occupied:
                self.assertFalse(bins & previous)
            occupied.append(bins)

    def test_targets_cannot_change_context_or_identity(self):
        first = make_batch(self.record, [0], self.cfg)
        self.record['counts'][:, 50:60] += 10
        second = make_batch(self.record, [0], self.cfg)
        for a, b in zip(first[:3], second[:3]):
            torch.testing.assert_close(a, b)
        self.assertFalse(torch.equal(first[3], second[3]))
        self.assertFalse(first[1].requires_grad)

    def test_population_dropout_keeps_identity_count_alignment(self):
        self.record['counts'][:] = np.arange(5)[:, None]
        counts, ids, mask, future = make_batch(self.record, [0, 60, 120], self.cfg, np.random.default_rng(8))
        for i in range(3):
            chosen = counts[i, mask[i], 0].numpy().astype(int)
            np.testing.assert_array_equal(ids[i, mask[i]], self.record['identities'][chosen])
            np.testing.assert_array_equal(future[i, mask[i], 0], chosen)
        self.assertTrue(torch.equal(ids[~mask], torch.zeros_like(ids[~mask])))

    def test_forecast_and_geometry_train_state_but_not_fixed_identity(self):
        counts, identity, mask, target = make_batch(self.record, [0, 60, 120, 180], self.cfg)
        original = self.record['identities'].copy()
        model = PopulationForecastNuCLR(time_bins=50, bins_per_latent=5, dim=16,
                                       heads=4, dropout=0, forecast_bins=10, forecast_state_dim=8)
        model.projector.requires_grad_(False)
        state = model(counts, mask).population_state
        rates = model.forecaster(identity, state[:, None].expand(-1, 5, -1))
        loss = poisson_nll(rates, target).mean()
        harm = symmetric_swap_harm(model.forecaster, identity, state, target, mask)
        geometry, stats = swap_ranking_loss(state, harm, margin=1, min_harm_gap=0)
        self.assertFalse(harm.requires_grad)
        self.assertGreater(stats['geometry_triplets'], 0)
        gradient = torch.autograd.grad(geometry, model.forecaster.state_encoder[1].weight, retain_graph=True)[0]
        self.assertGreater(gradient.norm().item(), 0)
        (loss + .1 * geometry).backward()
        self.assertGreater(model.read_in.weight.grad.norm().item(), 0)
        self.assertIsNone(identity.grad)
        self.assertTrue(all(p.grad is None for p in model.projector.parameters()))
        np.testing.assert_array_equal(self.record['identities'], original)


if __name__ == '__main__':
    unittest.main()
