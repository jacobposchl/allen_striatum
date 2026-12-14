from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace

from src.training.selective_neighbors import evidence_gates, rate_matched_candidates, selective_loss
from src.experiments.reconstruction.selective_neighbors import calibration_rows


def test_evidence_requires_both_halves_and_useful_predictions():
    options = SimpleNamespace(standard_errors=2., equivalence_margin=.05, max_extra_weight=1.)
    own = torch.full((16, 3), .2)
    zero = torch.ones_like(own)
    donor = own[..., None].expand(-1, -1, 2).clone()
    donor[:, 0, 0] += .2  # Reproducibly different, with useful own prediction.
    donor[:8, 1, 0] += .2  # One-half evidence must not pass.
    zero[:, 2] = .1  # Apparently equivalent but neither beats baseline.
    focus, share, distinct = evidence_gates(own, donor, zero, torch.ones(3, 2, dtype=torch.bool), options)
    assert focus.tolist() == [1., 0., 0.]
    assert distinct.sum() == 1
    assert share.tolist() == [[False, True], [False, True], [False, False]]
    donor[:, 0, 0] = own[:, 0]+.02  # Reliable, but inside the equivalence band.
    focus, share, distinct = evidence_gates(own, donor, zero, torch.ones(3, 2, dtype=torch.bool), options)
    assert focus[0] == 0 and share[0, 0] and not distinct[0, 0]
    assert not (share & distinct).any()


def test_selective_gradients_do_not_reward_wrong_predictions():
    own = torch.ones(4, 2, requires_grad=True)
    donor = torch.ones(4, 2, 2, requires_grad=True)
    focus = torch.tensor([1., 0.], requires_grad=True)
    share = torch.tensor([[False, True], [False, False]])
    focused, shared = selective_loss(own, donor, torch.ones(4), focus, share)
    (focused+shared).backward()
    assert (own.grad[:, 0] > 0).all() and (own.grad[:, 1] == 0).all()
    assert (donor.grad[:, 0, 1] > 0).all() and (donor.grad[:, 0, 0] == 0).all()
    assert focus.grad is None


def test_neighbor_matching_excludes_session_and_distant_rates():
    pool = torch.tensor([[1., 0.], [1., .1], [1., .2], [0., 1.]])
    indices, valid = rate_matched_candidates(pool[:1], pool, np.array([2.]),
        np.array([2., 2., 20., 2.]), np.array(['a', 'b', 'c', 'd']), 'a', 2, 1.5)
    assert indices.tolist() == [[1, 3]] and valid.all()
    _, valid = rate_matched_candidates(pool[:1], pool, np.array([200.]),
        np.array([2., 2., 20., 2.]), np.array(['a', 'b', 'c', 'd']), 'a', 2, 1.5)
    assert not valid.any()


def test_calibration_response_windows_do_not_overlap():
    times = np.arange(200)*2.
    record = {'trials': pd.DataFrame({'onset_s': times})}
    training = torch.arange(10)
    chosen = calibration_rows(record, training, 32, np.random.default_rng(17), 3.5).numpy()
    assert (np.abs(times[chosen, None]-times[training][None]) >= 3.5).all()
    distance = np.abs(times[chosen, None]-times[chosen][None])
    assert (distance[np.triu_indices(32, 1)] >= 3.5).all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_evidence_requires_both_halves_and_useful_predictions()
    test_selective_gradients_do_not_reward_wrong_predictions()
    test_neighbor_matching_excludes_session_and_distant_rates()
    test_calibration_response_windows_do_not_overlap()
    print("Selective-neighbor gate, gradient, matching, and calibration checks passed.")
