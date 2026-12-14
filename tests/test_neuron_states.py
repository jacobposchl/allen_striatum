import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score

from src.experiments.reconstruction.neuron_states import ward_dispersion, partition_silhouettes, episode_ids, canonical_labels, fit_states
from src.experiments.reconstruction.neuron_state_gallery import trial_average
from src.experiments.reconstruction.neuron_states import average_latent_neighbors


def test_ward_dispersion_and_silhouette_match_direct_calculation():
    x=np.random.default_rng(4).normal(size=(50,4))
    tree=linkage(x,method='ward')
    partitions=cut_tree(tree,n_clusters=np.arange(1,6)).T
    scores=partition_silhouettes(squareform(pdist(x)),partitions)
    dispersion=ward_dispersion(tree,len(x),5)
    for k, labels in enumerate(partitions,start=1):
        direct=sum(((x[labels==c]-x[labels==c].mean(0))**2).sum() for c in np.unique(labels))
        np.testing.assert_allclose(dispersion[k-1],direct,atol=1e-9)
        if k>1:
            np.testing.assert_allclose(scores[k-1],silhouette_score(x,labels),atol=1e-12)


def test_recurrent_state_has_multiple_visits():
    labels=canonical_labels(np.array([7,7,4,7,7]))
    np.testing.assert_array_equal(labels,[1,1,2,1,1])
    np.testing.assert_array_equal(episode_ids(labels),[1,1,2,3,3])


def test_display_average_respects_condition_and_edges():
    counts=np.array([[0.],[100.],[2.],[102.],[4.],[104.]])
    averaged=trial_average(counts,['left','right']*3,3).ravel()
    np.testing.assert_allclose(averaged,[1,101,2,102,3,103])


def test_state_selection_separates_clear_groups_and_accepts_constant_cloud():
    rng=np.random.default_rng(4)
    x=np.r_[rng.normal([3.,0,0],.12,(70,3)),rng.normal([0,3.,0],.12,(70,3))]
    result=fit_states(x,6,20,42,'cpu')
    assert result[2]==2
    np.testing.assert_allclose(result[0],result[0].T,atol=1e-12)
    np.testing.assert_allclose(np.diag(result[0]),1)
    assert fit_states(np.ones((30,4)),6,20,42,'cpu')[2]==1


def test_euclidean_states_preserve_vector_magnitude():
    rng = np.random.default_rng(8)
    x = np.r_[rng.normal([2., 2.], .05, (30, 2)), rng.normal([8., 8.], .05, (30, 2))]
    result = fit_states(x, 5, 20, 42, 'cpu', metric='euclidean')
    np.testing.assert_allclose(result[0], squareform(pdist(x)), atol=1e-12)
    assert result[2] == 2
    for k, labels in enumerate(result[1][1:], start=1):
        np.testing.assert_allclose(result[5][k], silhouette_score(x, labels), atol=1e-12)
    assert fit_states(np.zeros((30, 2)), 5, 20, 42, 'cpu', metric='euclidean')[2] == 1


def test_neighbor_average_is_single_pass_includes_anchor_and_uses_metric():
    x = np.array([[1.,0.], [10.,0.], [1.,1.], [0.,2.]])
    original = x.copy()
    for metric, first_neighbor in [('cosine', 1), ('euclidean', 2)]:
        averaged, indices = average_latent_neighbors(x, 1, metric)
        assert indices[0, 0] == first_neighbor
        assert np.all(indices[:,0] != np.arange(len(x)))
        np.testing.assert_allclose(averaged, (original+original[indices[:,0]])/2)
        np.testing.assert_array_equal(x, original)
    averaged, indices = average_latent_neighbors(x, 3, 'euclidean')
    np.testing.assert_allclose(averaged, np.tile(x.mean(0), (len(x),1)))
