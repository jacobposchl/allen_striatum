import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.experiments.reconstruction.gpu_kmeans import fit_kmeans
from src.experiments.reconstruction.response_family_sweep import family_agreement, excluded_family_templates


def test_weighted_kmeans_matches_repeated_points():
    rng = np.random.default_rng(5)
    points = np.concatenate([rng.normal(center, .2, (30, 4)) for center in [-5, 0, 5]]).astype('float32')
    weights = rng.integers(0, 4, len(points))
    expected = KMeans(3, n_init=10, random_state=42).fit(np.repeat(points, weights, axis=0))
    for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
        result = fit_kmeans(torch.tensor(points, device=device), 3, 42,
                            weights=torch.tensor(weights, dtype=torch.float32, device=device))
        labels = result['labels'].cpu().numpy()
        assert adjusted_rand_score(expected.predict(points), labels) == 1
        centers = result['centers'].cpu().numpy()
        for label in range(3):
            chosen = labels == label
            np.testing.assert_allclose(centers[label], np.average(points[chosen], axis=0, weights=weights[chosen]), atol=1e-5)
        direct_inertia = (((points-centers[labels])**2).sum(1)*weights).sum()
        np.testing.assert_allclose(result['inertia'], direct_inertia, rtol=.001)
        assert result['converged']


def test_family_agreement_excludes_all_points_from_query_group():
    rng = np.random.default_rng(1)
    shapes = rng.normal(size=(30, 8))
    shapes -= shapes.mean(1, keepdims=True)
    shapes /= shapes.std(1, keepdims=True)
    shapes[0] = 0
    valid = np.arange(30) != 0
    labels = np.arange(30) % 3
    grouping = np.repeat(np.arange(6), 5)
    score, _, _ = family_agreement(shapes, valid, labels, grouping, 3)
    reference, _, _ = excluded_family_templates(shapes, valid, labels, grouping, 3)
    assert np.isnan(score[0])
    for i in range(1, 30):
        keep = valid & (labels == labels[i]) & (grouping != grouping[i])
        np.testing.assert_allclose(reference[i], shapes[keep].mean(0), atol=1e-12)
        expected = np.corrcoef(shapes[i], shapes[keep].mean(0))[0, 1]
        np.testing.assert_allclose(score[i], expected, atol=1e-12)


def test_family_without_other_groups_has_undefined_agreement():
    shapes = np.array([[-1., 0, 1], [-1., 0, 1]])
    score, _, _ = family_agreement(shapes, np.ones(2, bool), np.zeros(2, int), np.zeros(2, int), 1)
    assert np.isnan(score).all()


def test_direct_r_squared_penalizes_amplitude_and_timing():
    from sklearn.metrics import r2_score
    from src.experiments.reconstruction.response_family_scores import response_scores
    curve = np.array([-1., -1, 0, 2, 1, 0, -1])
    observed = np.tile(curve, (4, 1))
    predicted = np.stack([curve, .1*curve, np.roll(curve, 3), np.full_like(curve, curve.mean())])
    scores = response_scores(observed, predicted)
    for i in range(4):
        np.testing.assert_allclose(scores['r2'][i], r2_score(observed[i], predicted[i]), atol=1e-12)
    np.testing.assert_allclose(scores['r'][:2], [1, 1], atol=1e-12)
    assert scores['r2'][1] < .3
    assert scores['r2'][2] < 0
    assert scores['r2'][3] == 0
    flat = response_scores(np.zeros((1, 7)), np.zeros((1, 7)))
    assert np.isnan(flat['r2'][0])
