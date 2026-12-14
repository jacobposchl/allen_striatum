"""Verify exact loss/gradient equivalence and tie-aware retrieval diagnostics."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from src.experiments.tuning.rate_diagnostics import anchor_losses, directional_metrics
from src.training.contrastive import symmetric_nuclr_loss


def test_loss_and_gradient_equivalence():
    torch.manual_seed(3)
    a, b = torch.randn(7, 5, requires_grad=True), torch.randn(9, 5, requires_grad=True)
    x, y = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    ra, rb = torch.tensor([0, 3, 6]), torch.tensor([1, 6, 8])
    losses = anchor_losses(x, y, ra, rb, .15)
    reference = symmetric_nuclr_loss(x[None], y[None], ra[None], rb[None],
        torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 7, dtype=torch.bool), torch.ones(1, 9, dtype=torch.bool))[0]
    torch.testing.assert_close(losses.mean(), reference)
    actual = torch.autograd.grad(losses.mean(), (a, b), retain_graph=True)
    expected = torch.autograd.grad(reference, (a, b), retain_graph=True)
    for first, second in zip(actual, expected):
        torch.testing.assert_close(first, second)
    contributions = [torch.autograd.grad(loss, (a, b), retain_graph=True) for loss in losses]
    for i, gradient in enumerate(actual):
        torch.testing.assert_close(torch.stack([pair[i] for pair in contributions]).mean(0), gradient)


def test_retrieval_ties_and_specificity():
    same = F.normalize(torch.ones(8, 4), dim=-1)
    index = torch.arange(8)
    metrics = directional_metrics(same, same, index, index)
    torch.testing.assert_close(metrics['retrieval'], torch.full((8,), 1 / 8))
    torch.testing.assert_close(metrics['rank_fraction'], torch.full((8,), .5))
    torch.testing.assert_close(metrics['excess_cosine'], torch.zeros(8))
    metrics = directional_metrics(torch.eye(8), torch.eye(8), index, index)
    torch.testing.assert_close(metrics['retrieval'], torch.ones(8))
    torch.testing.assert_close(metrics['rank_fraction'], torch.zeros(8))
    torch.testing.assert_close(metrics['excess_cosine'], torch.ones(8))


if __name__ == '__main__':
    test_loss_and_gradient_equivalence()
    test_retrieval_ties_and_specificity()
    print('Rate diagnostic loss, gradient, and retrieval checks passed.')
