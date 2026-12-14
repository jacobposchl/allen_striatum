"""Checkpoint roundtrip, held-out split, and Ward geometry checks."""
import io

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform

from src.models.dunl_contrastive import DUNLContrastive, identity_loss
from src.experiments.responses.dunl_contrastive_train import training_state
from src.experiments.responses.dunl_contrastive_continue import restore_training
from src.experiments.responses.dunl_contrastive_evaluate import functional_prediction
from src.experiments.responses.dunl_contrastive_similarity import similarity_geometry, ward_order


def test_optimizer_and_random_state_roundtrip():
    cfg = OmegaConf.load('src/configs/dunl_hybrid_contrastive.yaml')
    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = DUNLContrastive(cfg.model).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    rng = np.random.default_rng(7)
    anchors = [(0, 0), (0, 1), (0, 2)]

    def step(model, optimizer, rng, anchors):
        rng.shuffle(anchors)
        x = torch.randn(1, 3, 10, 110)*float(rng.uniform(.8, 1.2))
        mask = torch.ones(1, 3, dtype=torch.bool)
        optimizer.zero_grad(set_to_none=True)
        _, first = model(x, mask)
        _, second = model(x+.03*torch.randn_like(x), mask)
        loss, _ = identity_loss(first, second, mask, .15)
        loss.backward()
        optimizer.step()

    step(model, optimizer, rng, anchors)
    buffer = io.BytesIO()
    torch.save(training_state(model, optimizer, rng, anchors, 1, cfg,
        np.zeros(10), np.ones(10), []), buffer)
    step(model, optimizer, rng, anchors)
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    buffer.seek(0)
    saved = torch.load(buffer, map_location='cpu', weights_only=False)
    resumed = DUNLContrastive(cfg.model).train()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.0003)
    resumed_rng = np.random.default_rng(99)
    resumed_anchors = []
    result = restore_training(resumed, resumed_optimizer, saved, [], resumed_anchors, resumed_rng, [], cfg)
    assert result['method'] == 'saved_complete_training_state'
    step(resumed, resumed_optimizer, resumed_rng, resumed_anchors)
    for key, actual in resumed.state_dict().items():
        torch.testing.assert_close(actual, expected[key], atol=0, rtol=0)
    assert anchors == resumed_anchors


def test_ward_uses_euclidean_cosine_geometry():
    rng = np.random.default_rng(4)
    values, similarity = similarity_geometry(rng.normal(size=(20, 4, 8)))
    np.testing.assert_allclose(squareform(pdist(values))**2, 2*(1-similarity), atol=2e-7)
    tree, order = ward_order(values)
    assert tree.shape == (19, 4)
    np.testing.assert_array_equal(np.sort(order), np.arange(20))
    assert np.all(np.diff(tree[:, 2]) >= -1e-10)


def test_functional_validation_does_not_score_test_trials():
    cfg = OmegaConf.load('src/configs/dunl_hybrid_contrastive.yaml')
    cfg.evaluation.profile_neighbors = 1
    units = pd.DataFrame({'unit_index': [0, 1], 'recording_file': ['a', 'b'], 'animal': [1, 2]})
    sessions = []
    for i, name in enumerate(['a', 'b']):
        sessions.append(dict(units=units.iloc[[i]], recording_file=name,
            trials=pd.DataFrame({'split': ['train', 'validation', 'test'], 'condition_id': [0, 0, 0]}),
            counts=np.repeat(np.array([2., 2., 5.])[:, None, None], 110, axis=2)))
    profiles = dict(train_smooth=np.full((2, 4, 110), 2.), background=np.full((2, 110), 2.),
        learned=np.array([[1., 2.], [2., 1.]]), direct=np.array([[1., 2.], [2., 1.]]))
    validation, _ = functional_prediction(sessions, units, profiles, cfg, split='validation')
    test, _ = functional_prediction(sessions, units, profiles, cfg, split='test')
    np.testing.assert_allclose(validation[validation.method.eq('fixed_background')].mse, 0)
    np.testing.assert_allclose(test[test.method.eq('fixed_background')].mse, 4.5)
