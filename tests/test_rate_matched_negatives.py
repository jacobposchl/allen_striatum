"""Check weighted negative denominators, gradients, masking, and baseline behavior."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn.functional import normalize
from src.training.contrastive import symmetric_nuclr_loss, rate_matched_denominator


def test_rate_matching():
    torch.manual_seed(9)
    raw_a = torch.randn(1, 4, 6, requires_grad=True)
    raw_b = torch.randn(1, 5, 6, requires_grad=True)
    a, b = normalize(raw_a, dim=-1), normalize(raw_b, dim=-1)
    ra, rb = torch.tensor([[0, 1, 2, 0]]), torch.tensor([[1, 2, 0, 0]])
    anchors = torch.tensor([[True, True, True, False]])
    ma, mb = torch.tensor([[True, True, True, False]]), torch.tensor([[True, True, True, True, False]])
    rates_a, rates_b = torch.tensor([[1., 4., 16., float('nan')]]), torch.tensor([[16., 1., 4., 64., float('nan')]])
    args = (a, b, ra, rb, anchors, ma, mb)
    kwargs = dict(unit_rates_a=rates_a, unit_rates_b=rates_b, negative_rate_bandwidth=.5)
    result = symmetric_nuclr_loss(*args, **kwargs)
    terms = []
    for i, j in zip(ra[0, :3], rb[0, :3]):
        for source, other, src_rates, other_rates, u, v, n, m in [
            (a[0], b[0], rates_a[0], rates_b[0], i, j, 3, 4),
            (b[0], a[0], rates_b[0], rates_a[0], j, i, 4, 3)]:
            candidate = torch.cat([other[:v], other[v+1:m], source[:u], source[u+1:n]])
            candidate_rates = torch.cat([other_rates[:v], other_rates[v+1:m], src_rates[:u], src_rates[u+1:n]])
            logits = candidate @ source[u] / .15
            weights = .05 + .95*torch.exp(-.5*((torch.log2(src_rates[u])-torch.log2(candidate_rates))/.5)**2)
            weights = weights / weights.mean()
            terms.append(-(source[u] @ other[v])/.15 + torch.logsumexp(logits+weights.log(), dim=0))
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(result[0], expected)
    actual_grads = torch.autograd.grad(result[0], (raw_a, raw_b), retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (raw_a, raw_b), retain_graph=True)
    for actual, target in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, target)
        assert torch.isfinite(actual).all()
    baseline = symmetric_nuclr_loss(*args)
    # Monitoring uses the original, unweighted retrieval scores.
    for actual, target in zip(result[1:], baseline[1:]):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    for full in [True, False]:
        plain = symmetric_nuclr_loss(*args, full_denominator=full)
        uniform = symmetric_nuclr_loss(*args, full_denominator=full, unit_rates_a=torch.ones_like(rates_a),
                                       unit_rates_b=torch.ones_like(rates_b), negative_rate_bandwidth=.5)
        for actual, target in zip(uniform, plain):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'require fixed rates'):
        symmetric_nuclr_loss(*args, negative_rate_bandwidth=.5)


def test_weight_mass_and_empty_rows():
    logits = torch.tensor([[[0., 0., float('-inf'), 0.], [float('-inf')]*4]], requires_grad=True)
    adjusted = rate_matched_denominator(logits, torch.tensor([[4., 1.]]), torch.tensor([[4., 8., 4., 64.]]), .5, .05, .1)
    weights = adjusted.exp()
    torch.testing.assert_close(weights.sum(-1), torch.tensor([[3., 0.]]))
    assert weights[0, 0, 0] > weights[0, 0, 1] > weights[0, 0, 3] > 0
    assert weights[0, 0, 2] == 0
    weights.sum().backward()
    assert torch.isfinite(logits.grad).all()


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_rate_matching()
    test_weight_mass_and_empty_rows()
    print('Rate-matched loss and gradients match manual calculations; masks, total weight, retrieval metrics, and uniform-weight compatibility passed.')
