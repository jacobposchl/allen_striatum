"""Exact mean-gradient replay and ragged cross-session neuron substitutions."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import numpy as np
import torch
from torch.nn import functional as F

from src.models.nuclr import NuCLR
from src.experiments.reconstruction.finetune_identities import session_means, replay_mean_gradients
from src.training.cross_session_geometry import neuron_substitution_harm


def test_full_mean_gradient_replay():
    torch.manual_seed(31)
    torch.backends.mha.set_fastpath_enabled(False)
    model = NuCLR(time_bins=10, bins_per_latent=2, dim=8, heads=2, dropout=.5).eval()
    reference = copy.deepcopy(model)
    contexts = {'a': np.random.default_rng(4).poisson(.4, (5, 3, 10)).astype(np.float32),
                'b': np.zeros((3, 2, 10), dtype=np.float32)}
    targets = {k: torch.randn(v.shape[1], 8) for k, v in contexts.items()}
    means = session_means(model, contexts, 2, 'cpu')
    # Two minibatch losses reuse each session mean, with an intervening decoder update
    # represented by different fixed target values. Silent windows remain included.
    for shift in [0., .3]:
        sum((F.layer_norm(value, (8,))-targets[key]-shift).square().mean()
            for key, value in means.items()).backward()
    replay_mean_gradients(model, contexts, means, 2, 'cpu', 2)
    full = {key: reference.encode(torch.from_numpy(value)).double().mean(0).float()
            for key, value in contexts.items()}
    loss = sum((F.layer_norm(value, (8,))-targets[key]-shift).square().mean()
               for shift in [0., .3] for key, value in full.items())/2
    loss.backward()
    for (name, value), (_, expected) in zip(model.named_parameters(), reference.named_parameters()):
        if name.startswith('projector'):
            assert value.grad is None
        else:
            torch.testing.assert_close(value.grad, expected.grad, atol=2e-6, rtol=3e-5, msg=name)
    assert model.read_in.weight.grad.norm() > 0


def test_neuron_substitution_ragged_groups():
    class Decoder:
        def predict(self, identities, states):
            return (states @ identities.T)[..., None].expand(-1, -1, 3)
    torch.manual_seed(22)
    model = Decoder()
    states = torch.randn(5, 4, requires_grad=True)
    groups, weights = [], []
    for n_trials, n_units in [(2, 3), (3, 2)]:
        target = torch.randn(n_trials, n_units, 3)
        hidden = torch.ones_like(target, dtype=torch.bool); hidden[..., 1] = False
        groups.append((torch.randn(n_units, 4, requires_grad=True), target, hidden))
        weights.append(torch.arange(1, n_trials+1).float())
    actual = neuron_substitution_harm(model, groups, states, weights)
    donors = torch.cat([g[0] for g in groups])
    manual = torch.zeros(5, 5)
    n_start = t_start = 0
    for (identities, targets, hidden), weight in zip(groups, weights):
        for i in range(len(identities)):
            for j in range(len(donors)):
                prediction = model.predict(donors[j:j+1], states[t_start:t_start+len(targets)])[:, 0]
                error = ((prediction-targets[:, i]).square()*hidden[:, i]).sum(-1)/hidden[:, i].sum(-1)
                manual[n_start+i, j] = (error*weight).sum()/weight.sum()
        n_start += len(identities); t_start += len(targets)
    harm = manual-manual.diagonal()[:, None]
    torch.testing.assert_close(actual, (harm+harm.T)/2)
    assert not actual.requires_grad
    changed = [(groups[0][0], groups[0][1], groups[0][2]),
               (groups[1][0]+2, groups[1][1], groups[1][2])]
    altered = neuron_substitution_harm(model, changed, states, weights)
    assert not torch.equal(actual[:3, 3:], altered[:3, 3:])


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_full_mean_gradient_replay()
    test_neuron_substitution_ragged_groups()
    print('Exact full-window gradients and cross-session neuron substitution tests passed.')
