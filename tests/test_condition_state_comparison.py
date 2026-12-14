import numpy as np
from sklearn.metrics import adjusted_rand_score, r2_score

from src.experiments.reconstruction.condition_state_comparison import (
    cluster_matrix, cosine_distance, excluded_templates)
from src.experiments.reconstruction.response_family_scores import response_scores


def test_query_group_is_completely_excluded_and_partial_groups_weighted():
    observed = np.array([[1., 2, 4], [4., 0, 3], [2., 7, 1], [20., 1, 0]])
    weights = np.array([3., 3, 1, 3])
    labels = np.array([1, 1, 1, 2])
    predictions, templates, sizes = excluded_templates(observed, weights, labels)
    np.testing.assert_allclose(predictions[0], (3*observed[1]+observed[2])/4)
    np.testing.assert_allclose(predictions[2], (observed[0]+observed[1])/2)
    assert np.isnan(predictions[3]).all()
    np.testing.assert_array_equal(sizes, [3, 3, 3, 1])
    np.testing.assert_allclose(templates[1], np.average(observed[:3], axis=0, weights=weights[:3]))
    changed = observed.copy()
    changed[0] *= 1000
    changed_predictions, _, _ = excluded_templates(changed, weights, labels)
    np.testing.assert_allclose(changed_predictions[0], predictions[0])


def test_scores_use_direct_r_squared_and_mark_undefined_cases():
    y = np.array([[0., 1, 3, 2], [0., 1, 3, 2], [0., 0, 0, 0], [0., 1, 3, 2]])
    predicted = np.array([[0., .1, .3, .2], [1., 1, 1, 1], [0., 0, 0, 0], [np.nan]*4])
    scores = response_scores(y, predicted)
    assert np.isclose(scores['r'][0], 1)
    for index in (0, 1):
        np.testing.assert_allclose(scores['r2'][index], r2_score(y[index], predicted[index]))
    assert scores['r2'][0] < 0
    assert np.isnan(scores['r'][1:]).all()
    assert np.isnan(scores['r2'][2:]).all()


def test_matrix_methods_recover_separated_groups_and_ward_geometry():
    rng = np.random.default_rng(10)
    vectors = np.r_[np.array([1., .05, .05])+rng.normal(0, .01, (8, 3)),
                    np.array([.05, 1., .05])+rng.normal(0, .01, (8, 3))]
    distance = cosine_distance(vectors)
    normalized = vectors/np.linalg.norm(vectors, axis=1, keepdims=True)
    direct = np.linalg.norm(normalized[:, None]-normalized[None], axis=2)
    np.testing.assert_allclose(np.sqrt(2*distance), direct, atol=1e-7)
    bandwidth = np.median(distance[np.triu_indices(16, 1)])
    fits = cluster_matrix(distance, [2], ['ward', 'average', 'spectral'], bandwidth, 42)
    for labels in fits.values():
        assert adjusted_rand_score(np.repeat([0, 1], 8), labels) == 1
