"""Leakage and masking checks for the forecasting pilot."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.forecasting.data import ForecastRecording
from src.models.population_forecast import PopulationForecastNuCLR, poisson_nll
from src.training.population_geometry import symmetric_swap_harm, swap_ranking_loss


class PopulationForecastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2)

    def test_padding_cannot_change_real_embeddings_or_population_state(self):
        model = PopulationForecastNuCLR(time_bins=20, bins_per_latent=5, dim=16,
                                       forecast_bins=4, forecast_state_dim=8).eval()
        counts = torch.poisson(torch.full((1, 3, 20), .2))
        clean = model(counts)
        padded = torch.cat([counts, torch.full((1, 2, 20), float('nan'))], dim=1)
        result = model(padded, torch.tensor([[True, True, True, False, False]]))
        torch.testing.assert_close(clean.population_state, result.population_state)
        torch.testing.assert_close(clean.projection, result.projection[:, :3])
        self.assertTrue(torch.equal(result.projection[:, 3:], torch.zeros(1, 2, 16)))

    def test_forecast_gradients_reach_identity_and_state(self):
        model = PopulationForecastNuCLR(time_bins=20, bins_per_latent=5, dim=16,
                                       forecast_bins=4, forecast_state_dim=8)
        reference = model(torch.rand(2, 3, 20))
        context = model(torch.rand(2, 3, 20))
        reference.projection.retain_grad()
        context.population_state.retain_grad()
        rates = model.forecaster(reference.projection,
                                 context.population_state[:, None].expand(-1, 3, -1))
        poisson_nll(rates, torch.zeros_like(rates)).mean().backward()
        for gradient in [reference.projection.grad, context.population_state.grad]:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_forecast_swap_geometry_masks_padding_and_trains_state_only(self):
        model = PopulationForecastNuCLR(time_bins=20, bins_per_latent=5, dim=16,
                                       heads=4, dropout=0, forecast_bins=4, forecast_state_dim=8)
        reference = model(torch.rand(4, 3, 20))
        context = model(torch.rand(4, 3, 20))
        mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.bool)
        target = torch.poisson(torch.full((4, 3, 4), .5))
        target[~mask] = float('nan')
        identity = reference.projection.masked_fill(~mask[..., None], float('nan'))
        harm = symmetric_swap_harm(model.forecaster, identity, context.population_state, target, mask, 2)
        expected = torch.empty(4, 4)
        with torch.no_grad():
            for i in range(4):
                for j in range(4):
                    rates = model.forecaster(identity[i, mask[i]],
                                             context.population_state[j].expand(int(mask[i].sum()), -1))
                    expected[i, j] = poisson_nll(rates, target[i, mask[i]]).mean()
        increase = expected - expected.diagonal()[:, None]
        torch.testing.assert_close(harm, (increase + increase.T) / 2, atol=1e-6, rtol=1e-5)
        self.assertFalse(harm.requires_grad)
        reference.projection.retain_grad()
        loss, stats = swap_ranking_loss(context.population_state, harm, margin=1, min_harm_gap=0)
        self.assertGreater(stats['geometry_triplets'], 0)
        loss.backward()
        self.assertGreater(model.forecaster.state_encoder[1].weight.grad.norm().item(), 0)
        self.assertIsNone(model.forecaster.decoder[0].weight.grad)
        self.assertIsNone(reference.projection.grad)

    def synthetic_recording(self):
        data = ForecastRecording.__new__(ForecastRecording)
        data.cfg = OmegaConf.create({'sampling': {'min_unit_fraction': .5}})
        data.context_bins, data.future_bins = 10, 3
        data.bin_size, data.origin = .1, 0
        data.domains = {name: np.array([bounds]) for name, bounds in
                        {'train': (0, 100), 'probe': (110, 160), 'test': (170, 220)}.items()}
        data.units = pd.DataFrame({'id': range(5)})
        data.counts = np.ones((5, 220), dtype=np.uint16)
        return data

    def test_targets_and_holdouts_cannot_enter_context(self):
        data = self.synthetic_recording()
        pairs = data.training_pairs(np.random.default_rng(1))
        for a, b in pairs:
            self.assertLessEqual(a + 10, b)
            self.assertLessEqual(b + 13, 100)
        first = data.batch([(0, 20)], np.random.default_rng(2), 'cpu')
        data.counts[:, 30:33] = 9
        data.counts[:, 100:] = 42
        second = data.batch([(0, 20)], np.random.default_rng(2), 'cpu')
        torch.testing.assert_close(first['window_a'], second['window_a'])
        torch.testing.assert_close(first['window_b'], second['window_b'])
        self.assertFalse(torch.equal(first['future'], second['future']))
        with self.assertRaises(ValueError):
            data.batch([(0, 90)], np.random.default_rng(2), 'cpu')
        with self.assertRaises(ValueError):
            data.batch([(15, 20)], np.random.default_rng(2), 'cpu')

    def test_trial_windows_keep_all_offsets_in_same_partition(self):
        data = self.synthetic_recording()
        data.trials = pd.DataFrame([
            dict(id=i, stored_trial_index=i, usable=True, animal_response=i % 2,
                 choice_time=t, rewarded=1, goCue_start_time=t - .3,
                 previous_left=0, previous_right=1, previous_reward=0)
            for i, t in enumerate([12.5, 13, 18.5, 19, 11.5, 21.8])])
        windows = data.choice_windows([-.5, 0, .5])
        self.assertEqual(set(windows.trial_id), {0, 1, 2, 3})
        for row in windows.itertuples():
            low, high = data.domains[row.partition][0]
            self.assertGreaterEqual(row.end_bin - data.context_bins, low)
            self.assertLessEqual(row.end_bin + data.future_bins, high)

    def test_pairs_never_bridge_disjoint_training_segments(self):
        data = self.synthetic_recording()
        data.domains['train'] = np.array([[0, 30], [80, 105], [170, 200]])
        for seed in range(10):
            pairs = data.training_pairs(np.random.default_rng(seed))
            self.assertTrue(any(current >= 170 for _, current in pairs))
            for reference, current in pairs:
                self.assertTrue(any(a <= reference and reference + 10 <= b
                                    for a, b in data.domains['train']))
                self.assertTrue(any(a <= current and current + 13 <= b
                                    for a, b in data.domains['train']))
                self.assertLessEqual(reference + 10, current)
            data.batch(pairs, np.random.default_rng(seed), 'cpu')
        with self.assertRaises(ValueError):
            data.batch([(25, 85)], np.random.default_rng(0), 'cpu')
        with self.assertRaises(ValueError):
            data.batch([(0, 95)], np.random.default_rng(0), 'cpu')

    def test_checkpoint_preserves_cohort_provenance(self):
        from src.experiments.forecasting.train import run
        data = self.synthetic_recording()
        data.units['source_unit_row'] = np.arange(len(data.units))
        data.source_identity = 'synthetic-source'
        data.trials = pd.DataFrame({'id': [0]})
        data.partitions = pd.DataFrame({'partition': ['train']})
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / 'run'
            cfg = OmegaConf.create(dict(
                output=str(output), epochs=1, batch_size=2, cpu_threads=1, seed=0,
                device='cpu', bin_size_s=.1, forecast_weight=1,
                model=dict(time_bins=10, bins_per_latent=5, dim=16, heads=4,
                           forecast_bins=3, forecast_state_dim=8),
                optimizer=dict(learning_rate=.0003, weight_decay=.001, grad_clip=1),
                loss=dict(temperature=.15, decoupled=True, full_denominator=True)))
            with patch('src.experiments.forecasting.train.load_recordings',
                       return_value=({'example': data}, pd.DataFrame({'status': ['included']}))):
                with redirect_stdout(StringIO()):
                    run(cfg, evaluate=False)
            saved = torch.load(output / 'checkpoint.pt', weights_only=False)
            self.assertEqual(saved['recordings'], {'example': dict(
                source_identity='synthetic-source', source_unit_rows=list(range(5)))})
            self.assertEqual(saved['epoch'], 1)
            cfg.output = str(Path(temporary) / 'geometry_run')
            cfg.epochs = 2
            cfg.batch_size = 4
            cfg.geometry = dict(weight=.1, margin=1., min_harm_gap=0., warmup_epochs=1, chunk_size=2)
            with patch('src.experiments.forecasting.train.load_recordings',
                       return_value=({'example': data}, pd.DataFrame({'status': ['included']}))):
                with redirect_stdout(StringIO()):
                    run(cfg, evaluate=False)
            saved = torch.load(Path(cfg.output) / 'checkpoint.pt', weights_only=False)
            history = pd.read_csv(Path(cfg.output) / 'training.csv')
            self.assertEqual(history.geometry_active.to_list(), [False, True])
            self.assertEqual(saved['geometry_gradient']['epoch'], 2)
            self.assertGreater(saved['geometry_gradient']['norm'], 0)
            self.assertGreater(history.geometry_triplets.iloc[-1], 0)


if __name__ == '__main__':
    unittest.main()
