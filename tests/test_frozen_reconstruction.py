"""Cross-recording teacher costs, fixed identities, and hidden-spike isolation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from omegaconf import OmegaConf

from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.training.cross_session_geometry import trial_substitution_harm
from src.experiments.reconstruction.frozen_train import mixed_session_steps


def test_cross_recording_costs():
    class Decoder:
        def predict(self, identities, states):
            return (states @ identities.T)[..., None].expand(-1, -1, 3)
    torch.manual_seed(7)
    model = Decoder()
    states = torch.randn(5, 4, requires_grad=True)
    groups = []
    for n_trials, n_units in [(2, 3), (3, 7)]:
        identities = torch.randn(n_units, 4)
        targets = torch.randn(n_trials, n_units, 3)
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[:, :, 0] = False
        groups.append((identities, targets, mask))
    actual = trial_substitution_harm(model, groups, states)
    manual = torch.empty(5, 5)
    offset = 0
    for identities, targets, mask in groups:
        for i in range(len(targets)):
            for j in range(len(states)):
                pred = model.predict(identities, states[j:j+1])[0]
                manual[offset+i, j] = (((pred-targets[i])**2*mask[i]).sum(-1)/mask[i].sum(-1)).mean()
        offset += len(targets)
    manual = manual-manual.diagonal()[:, None]
    torch.testing.assert_close(actual, (manual+manual.T)/2)
    assert not actual.requires_grad
    changed = states.detach().clone(); changed[2:] += 1
    new = trial_substitution_harm(model, groups, changed)
    assert not torch.equal(actual[:2, 2:], new[:2, 2:])


def test_fixed_identity_and_masking():
    cfg = OmegaConf.create(dict(model=dict(dim=8, heads=2, bins_per_latent=5, dropout=0., use_bout_events=True),
                                sampling=dict(duration=.4, bin_size=.02)))
    model = FrozenIdentityReconstruction(cfg, state_dim=4, hidden_dim=16, temporal_width=2).eval()
    assert not any(isinstance(m, torch.nn.Embedding) for m in model.modules())
    source = torch.randn(3, 8, requires_grad=True)
    identity = model.static_codes(source)
    assert not identity.requires_grad
    counts = torch.rand(2, 3, 20)
    baseline, scale, events = torch.ones(2, 3), torch.ones(3), torch.zeros(2, 2, 20)
    mask = torch.zeros(2, 3, 4, dtype=torch.bool); mask[..., 1] = True
    before = model(counts, baseline, scale, events, mask, identity, .02)
    altered = counts.clone(); altered[..., 5:10] = 1000
    after = model(altered, baseline, scale, events, mask, identity, .02)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    before[0].sum().backward()
    assert source.grad is None and model.state_head[0].weight.grad is not None


def test_epoch_coverage():
    for seed in range(10):
        records = {str(i): {'trials': range(n)} for i, n in enumerate([105, 48, 161, 50, 57, 108, 103, 96, 161, 24, 123])}
        work = mixed_session_steps(records, 8, np.random.default_rng(seed))
        for key, record in records.items():
            rows = np.concatenate([r.numpy() for step in work for k, r in step if k == key])
            np.testing.assert_array_equal(np.sort(rows), np.arange(len(record['trials'])))
        assert all(len(set(k for k, _ in step)) >= 2 for step in work)




def test_neighbor_agreement():
    import pandas as pd
    from src.experiments.reconstruction.frozen_neighbors import label_agreement
    values = np.array([[1., 0.], [1., .1], [-1., 0.], [-1., -.1]])
    frame = pd.DataFrame(dict(session=['a', 'a', 'b', 'b'], animal=['a', 'a', 'b', 'b'],
                              outcome_label=['r', 'o', 'r', 'o'], choice_label=['l', 'r', 'l', 'r']))
    metrics, sessions = label_agreement(values, frame, neighbors=1)
    assert metrics.loc[metrics.grouping.eq('session'), 'agreement'].iloc[0] == 1
    assert metrics.loc[metrics.grouping.eq('outcome_label'), 'agreement'].iloc[0] == 0
    np.testing.assert_allclose(metrics.random_expectation, 1/3)
    np.testing.assert_allclose(sessions.agreement, 1)
    np.testing.assert_allclose(sessions.random_expectation, 1/3)


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_cross_recording_costs()
    test_fixed_identity_and_masking()
    test_epoch_coverage()
    test_neighbor_agreement()
    print('Neighbor metrics, cross-session costs, frozen identities, masked-input isolation, and epoch coverage passed.')

