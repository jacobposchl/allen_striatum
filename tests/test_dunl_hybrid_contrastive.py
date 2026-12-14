"""Leakage and identity-objective checks for the exploratory contrastive pilot."""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.responses.dunl_contrastive_data import BEHAVIOR_COLUMNS
from src.experiments.responses.dunl_contrastive_matching import setup, standardize
from src.models.dunl_contrastive import DUNLContrastive, identity_loss


def synthetic_session():
    rng = np.random.default_rng(3)
    trials = pd.DataFrame(dict(split=['train']*32+['validation']*16+['test']*16,
        condition_id=np.tile(np.arange(4), 16), source_trial_row=np.arange(64),
        go_cue_s=np.arange(64)*10))
    for column in BEHAVIOR_COLUMNS:
        trials[column] = rng.normal(size=64)
    return dict(trials=trials, contributions=rng.normal(size=(64, 6, 8, 110)).astype(np.float32),
        log_gain=rng.normal(size=(64, 6)).astype(np.float32),
        units=pd.DataFrame({'unit_index': np.arange(6)}), recording_file='synthetic')


def test_matching_constraints_and_reference_independence():
    cfg = OmegaConf.load('src/configs/dunl_hybrid_contrastive.yaml')
    original = synthetic_session()
    session = deepcopy(original)
    setup([session], cfg)
    trials = session['trials']
    for partition in session['partitions']:
        assert not np.intersect1d(partition['reference'], partition['target']).size
        for neighbors in partition['neighbors'].values():
            for anchor, row in enumerate(neighbors):
                partners = row[row >= 0]
                assert trials.iloc[partners].split.eq(trials.iloc[anchor].split).all()
                assert trials.iloc[partners].condition_id.eq(trials.iloc[anchor].condition_id).all()
                assert np.all(abs(partners-anchor) >= cfg.matching.minimum_trial_separation)
    first = session['partitions'][0]
    original['contributions'][:, first['target']] *= 1000
    original['log_gain'][:, first['target']] += 100
    setup([original], cfg)
    np.testing.assert_array_equal(first['neighbors']['hybrid'], original['partitions'][0]['neighbors']['hybrid'])
    for a, b in zip(session['partitions'][::2], session['partitions'][1::2]):
        np.testing.assert_array_equal(a['reference'], b['target'])
        np.testing.assert_array_equal(a['target'], b['reference'])


def test_scaling_uses_training_only():
    values = np.array([[0., np.nan], [2., 1.], [4., 2.], [9., 100.]])
    training = np.array([True, True, True, False])
    before = standardize(values, training)
    values[-1] = -10000
    after = standardize(values, training)
    np.testing.assert_array_equal(before[training], after[training])
    assert np.isfinite(after).all()


def test_encoder_permutation_padding_and_gradients():
    cfg = OmegaConf.load('src/configs/dunl_hybrid_contrastive.yaml')
    torch.set_num_threads(2)
    torch.manual_seed(8)
    model = DUNLContrastive(cfg.model).eval()
    values = torch.randn(2, 4, 10, 110)
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    permutation = torch.tensor([2, 0, 3, 1])
    with torch.no_grad():
        embedding, projection = model(values, mask)
        permuted, _ = model(values[:, permutation], mask[:, permutation])
        torch.testing.assert_close(embedding, permuted[:, torch.argsort(permutation)], atol=1e-5, rtol=1e-4)
        values[~mask] = 1e4
        changed, _ = model(values, mask)
        torch.testing.assert_close(embedding[mask], changed[mask], atol=1e-5, rtol=1e-4)
    _, projection = model(values, mask)
    loss, accuracy = identity_loss(projection, projection, mask, .15)
    loss.backward()
    assert torch.isfinite(loss) and accuracy == 1
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_identity_loss_known_matching():
    vectors = torch.eye(4)[None]
    mask = torch.ones(1, 4, dtype=torch.bool)
    correct_loss, correct_accuracy = identity_loss(vectors, vectors, mask, .15)
    wrong_loss, wrong_accuracy = identity_loss(vectors, vectors.roll(1, 1), mask, .15)
    assert correct_accuracy == 1 and wrong_accuracy == 0 and correct_loss < wrong_loss
