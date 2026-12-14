"""Verify exclusion of self, unequal group sizes, and identity-invariant aggregation."""
import numpy as np

from src.embeddings.identity_distance_epochs import group_distances


def test_anchor_means_exclude_self_and_use_all_peers():
    distance = np.array([[99, 1, 2, 3, 4], [1, 99, 5, 6, 7], [2, 5, 99, 8, 9],
                         [3, 6, 8, 99, 10], [4, 7, 9, 10, 99]], dtype=float)
    labels = np.array(['a', 'a', 'b', 'b', 'b'])
    scores = group_distances(distance, labels)
    np.testing.assert_allclose(scores.same_distance, [1, 1, 8.5, 9, 9.5])
    np.testing.assert_allclose(scores.different_distance, [3, 6, 3.5, 4.5, 5.5])
    np.testing.assert_allclose(scores.gap, [2, 5, -5, -4.5, -4])
    np.testing.assert_array_equal(scores.same_peers, [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(scores.different_peers, [3, 3, 2, 2, 2])
    permutation = np.array([4, 1, 0, 3, 2])
    shuffled = group_distances(distance[np.ix_(permutation, permutation)], labels[permutation])
    np.testing.assert_allclose(shuffled.gap, scores.gap.to_numpy()[permutation])


if __name__ == '__main__':
    test_anchor_means_exclude_self_and_use_all_peers()
    print('Passed self-exclusion, unequal-group peer means, gap sign, and permutation checks.')
