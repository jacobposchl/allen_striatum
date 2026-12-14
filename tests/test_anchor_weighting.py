"""Weighted loss math, identity alignment, padding, and unchanged sample selection."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf
from src.data.dataset import RecordingView, selection_options
from src.data.loading import PairDataset, collate_pairs
from src.training.sampling import PairIndex, sample_pair
from src.training.contrastive import symmetric_nuclr_loss
from src.experiments.tuning.rate_diagnostics import anchor_losses


def test_weighted_loss():
    torch.manual_seed(6)
    a, b = torch.randn(8, 5, requires_grad=True), torch.randn(9, 5, requires_grad=True)
    x, y = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    ra, rb = torch.tensor([1, 4, 7]), torch.tensor([0, 3, 8])
    args = (x[None], y[None], ra[None], rb[None], torch.ones(1, 3, dtype=torch.bool),
            torch.ones(1, 8, dtype=torch.bool), torch.ones(1, 9, dtype=torch.bool))
    weights = torch.tensor([[2., 1., 2.]])
    baseline = symmetric_nuclr_loss(*args)
    uniform = symmetric_nuclr_loss(*args, anchor_weights=torch.ones_like(weights))
    for actual, expected in zip(uniform, baseline):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weighted = symmetric_nuclr_loss(*args, anchor_weights=weights)
    manual = (anchor_losses(x, y, ra, rb, .15) * weights[0]).sum() / weights.sum()
    torch.testing.assert_close(weighted[0], manual)
    ga = torch.autograd.grad(weighted[0], (a, b), retain_graph=True)
    gb = torch.autograd.grad(manual, (a, b), retain_graph=True)
    for actual, expected in zip(ga, gb):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(weighted[1:], baseline[1:]):
        torch.testing.assert_close(actual, expected)
    mask = torch.tensor([[True, True, False]])
    padded = symmetric_nuclr_loss(*args[:4], mask, *args[5:], anchor_weights=torch.tensor([[2., 1., 0.]]))[0]
    torch.testing.assert_close(padded, (anchor_losses(x, y, ra, rb, .15)[:2] * weights[0, :2]).sum() / 3)


def test_sampler_identity():
    cfg = OmegaConf.load('results/experiments/nuclr_3p5s_pilot/2026-10-27/165245_698434/contrastive_only_10epochs/config.yaml')
    view = RecordingView('745502/2024-12-10_12-06-14/experiment1_recording1', selection_options(cfg.data))
    try:
        key = ('745502', '2024-12-10_12-06-14/experiment1_recording1')
        pair = PairIndex(key, 20., 40., 7)
        plain = sample_pair(view, pair, cfg.sampling, True)
        dataset = PairDataset(None, cfg.sampling, anchor_weighting=dict(threshold_hz=1., weight=2.))
        dataset.sessions[key] = view
        weighted = dataset[pair]
        for name in ('window_a', 'window_b', 'units_a', 'units_b', 'anchor_units', 'anchor_rows_a', 'anchor_rows_b', 'starts'):
            np.testing.assert_array_equal(getattr(plain, name), getattr(weighted, name))
        np.testing.assert_array_equal(weighted.anchor_weights,
                                     np.where(view.firing_rates_hz[plain.anchor_units] < 1, 2, 1))
        batch = collate_pairs([plain, weighted])
        assert (batch['anchor_weights'][0, batch['anchor_mask'][0]] == 1).all()
        np.testing.assert_array_equal(batch['anchor_weights'][1, batch['anchor_mask'][1]], weighted.anchor_weights)
    finally:
        view.close()


if __name__ == '__main__':
    test_weighted_loss()
    test_sampler_identity()
    print('Anchor weighting math, gradients, sampler identity, and padding passed.')
