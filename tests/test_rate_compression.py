"""Rate scaling must preserve identities, padding, and old checkpoint behavior."""
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import unittest
import torch
from omegaconf import OmegaConf

from src.models.nuclr import NuCLR
from src.data.loading import PairDataset, collate_pairs
from src.training.sampling import PairIndex


def test_compressed_model_matches_explicit_input_scaling():
    torch.manual_seed(7)
    plain = NuCLR(time_bins=20, bins_per_latent=5, dim=8, heads=2, dropout=0).eval()
    compressed = NuCLR(time_bins=20, bins_per_latent=5, dim=8, heads=2, dropout=0,
                       rate_compression_power=.5).eval()
    compressed.load_state_dict(plain.state_dict(), strict=True)
    counts = torch.randint(0, 4, (2, 4, 20)).float()
    rates = torch.tensor([[.25, 1, 4, 16], [9, 4, 0, float('nan')]])
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    counts[1, 3] = float('nan')
    scales = torch.tensor([[1, 1, 2, 4], [3, 2, 1, 1]])
    with torch.no_grad():
        actual = compressed(counts, mask, unit_rates_hz=rates)
        expected = plain(counts/scales[..., None], mask)
    torch.testing.assert_close(actual.embedding, expected.embedding, rtol=0, atol=0)
    torch.testing.assert_close(actual.projection, expected.projection, rtol=0, atol=0)
    assert torch.isfinite(actual.embedding).all() and (actual.embedding[~mask] == 0).all()
    with unittest.TestCase().assertRaisesRegex(ValueError, 'requires fixed'):
        compressed(counts, mask)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'nonnegative'):
        compressed(counts, mask, unit_rates_hz=rates.masked_fill(mask, -1))
    # Packed and ordinary calls must use the same identity-aligned rates.
    packed_counts = torch.cat([counts[0], counts[1, :3]])
    packed_rates = torch.cat([rates[0], rates[1, :3]])
    torch.testing.assert_close(compressed.forward_packed(packed_counts, [4, 3], unit_rates_hz=packed_rates),
                               actual.embedding[mask])


def test_rates_follow_population_sampling_and_padding():
    class Session:
        n_units = 7
        firing_rates_hz = np.array([0, .5, 1, 4, 9, 16, 25.])

        def make_view(self, start, duration, bin_size):
            return np.arange(7), np.arange(7, dtype=np.float32)[:, None]*np.ones((7, 20), dtype=np.float32)

        def close(self):
            pass

    settings = OmegaConf.create(dict(duration=2., bin_size=.1, min_unit_fraction=.5))
    key = ('animal', 'session')
    dataset = PairDataset(None, settings, include_firing_rates=True)
    dataset.sessions[key] = Session()
    first, second = [dataset[PairIndex(key, 0, 2, seed)] for seed in [4, 9]]
    for sample in [first, second]:
        for side in ['a', 'b']:
            np.testing.assert_array_equal(getattr(sample, f'unit_rates_{side}'),
                                          Session.firing_rates_hz[getattr(sample, f'units_{side}')])
        np.testing.assert_array_equal(sample.unit_rates_a[sample.anchor_rows_a], sample.unit_rates_b[sample.anchor_rows_b])
    batch = collate_pairs([first, second])
    for i, sample in enumerate([first, second]):
        for side in ['a', 'b']:
            mask = batch[f'unit_mask_{side}'][i]
            np.testing.assert_array_equal(batch[f'unit_rates_{side}'][i, mask], getattr(sample, f'unit_rates_{side}'))
            assert (batch[f'unit_rates_{side}'][i, ~mask] == 0).all()
    with unittest.TestCase().assertRaisesRegex(ValueError, 'mix missing'):
        collate_pairs([first, replace(second, unit_rates_a=None, unit_rates_b=None)])


def test_disabled_transform_keeps_old_initialization_and_outputs():
    torch.manual_seed(17)
    original = NuCLR(time_bins=20, bins_per_latent=5, dim=8, heads=2, dropout=0).eval()
    torch.manual_seed(17)
    disabled = NuCLR(time_bins=20, bins_per_latent=5, dim=8, heads=2, dropout=0,
                     rate_compression_power=0).eval()
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, disabled.state_dict()[key], rtol=0, atol=0)
    counts = torch.ones(3, 20)
    torch.testing.assert_close(original(counts).embedding, disabled(counts).embedding, rtol=0, atol=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_compressed_model_matches_explicit_input_scaling()
    test_rates_follow_population_sampling_and_padding()
    test_disabled_transform_keeps_old_initialization_and_outputs()
    print('Rate compression, population alignment, padding, packed inference, and disabled-path tests passed.')
