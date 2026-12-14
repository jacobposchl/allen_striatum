"""Cross-session selection and direct donor gradient checks."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.training.global_neighbor_reconstruction import (
    cross_session_candidates, neuron_donor_loss, trial_donor_loss)


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(6, 3)

    def decode(self, identities, states):
        return self.linear(torch.cat((identities, states), -1))


def test_cross_session_candidates():
    pool = torch.tensor([[1., 0.], [.99, .01], [.8, .2], [.4, .6], [0., 1.], [-1., 0.]])
    sessions = np.array(['anchor', 'a', 'a', 'b', 'c', 'd'])
    result = cross_session_candidates(pool[:1], pool, sessions, 'anchor', np.random.default_rng(1))
    assert result[0, :2].tolist() == [1, 3]
    assert len(set(sessions[result[0]])) == 3
    assert 'anchor' not in sessions[result[0]]
    assert sessions[result[0, 2]] in ['c', 'd']


def test_direct_donor_losses():
    torch.manual_seed(4)
    model = Decoder()
    codes = torch.randn(2, 3, 3, requires_grad=True)
    states = torch.randn(4, 3, requires_grad=True)
    targets = torch.randn(4, 2, 3)
    hidden = torch.ones_like(targets, dtype=torch.bool); hidden[:, :, 1] = False
    weights = torch.tensor([1., 2., 1., 3.])
    actual, mixing = neuron_donor_loss(model, codes, states, targets, hidden, weights, .2)
    errors = torch.zeros(2, 3)
    for a in range(2):
        for k in range(3):
            prediction = model.decode(codes[a, k].expand(4, -1), states)
            per_trial = ((prediction-targets[:, a]).square()*hidden[:, a]).sum(-1)/2
            errors[a, k] = (per_trial*weights).sum()/weights.sum()
    expected_weights = torch.softmax(-errors.detach()/.2, -1)
    torch.testing.assert_close(mixing, expected_weights)
    torch.testing.assert_close(actual, (expected_weights*errors).sum(-1).mean())
    actual.backward()
    assert codes.grad.norm() > 0 and model.linear.weight.grad.norm() > 0
    assert states.grad is None and not mixing.requires_grad

    model.zero_grad()
    identities = torch.randn(5, 3, requires_grad=True)
    donor_states = torch.randn(2, 3, 3, requires_grad=True)
    targets = torch.randn(2, 5, 3)
    hidden = torch.ones_like(targets, dtype=torch.bool); hidden[..., 2] = False
    actual, mixing = trial_donor_loss(model, identities, donor_states, targets, hidden, .2)
    errors = torch.zeros(2, 3)
    for a in range(2):
        for k in range(3):
            prediction = model.decode(identities, donor_states[a, k].expand(5, -1))
            errors[a, k] = ((prediction-targets[a]).square()*hidden[a]).sum(-1).div(2).mean()
    expected_weights = torch.softmax(-errors.detach()/.2, -1)
    torch.testing.assert_close(actual, (expected_weights*errors).sum(-1).mean())
    actual.backward()
    assert donor_states.grad.norm() > 0 and model.linear.weight.grad.norm() > 0
    assert identities.grad is None and not mixing.requires_grad


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_cross_session_candidates()
    test_direct_donor_losses()
    print('Global retrieval, masked donor losses, and gradient directions passed.')
