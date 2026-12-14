import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from src.experiments.responses.dunl_shape_enrichment import unique_neuron_incidence, label_permutations, conditional_moments


def test_repeated_neuron_trials_count_once():
    neighbors=np.array([[0,1,2],[0,2,3]])
    matrix=unique_neuron_incidence(neighbors,np.array([10,10,20,30]),np.array([10,20]))
    np.testing.assert_array_equal(matrix.toarray(),[[1,1],[1,1]])


def test_permutations_preserve_stratum_counts():
    units=pd.DataFrame(dict(label=['D1','D2','D1','D2','D1'],recording_file=['a','a','a','a','b'],ccf_acronym=['CP','CP','ACB','ACB','CP']))
    assignments,strata=label_permutations(units,100,np.random.default_rng(0))
    for rows in strata:
        np.testing.assert_array_equal(assignments[rows].sum(axis=0),np.full(101,assignments[rows,0].sum()))
    assert np.any(assignments[:,1:]!=assignments[:,:1])


def test_conditional_moments_match_exhaustive_assignments():
    assignments=np.array([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1]],dtype=float)
    incidence=csr_matrix([[1.,0,1,0],[1,1,1,0],[1,1,1,1]])
    count,mean,sd=conditional_moments(incidence,assignments,[np.array([0,1]),np.array([2,3])])
    fractions=(incidence@assignments)/count[:,None]
    np.testing.assert_allclose(mean,fractions.mean(axis=1))
    np.testing.assert_allclose(sd,fractions.std(axis=1))


def test_region_permutations_preserve_recording_and_cell_type_counts():
    units=pd.DataFrame(dict(ccf_acronym=['CP','ACB','CP','ACB','CP'],recording_file=['a','a','a','a','b'],label=['D1','D1','Unlabeled','Unlabeled','D2']))
    assignments,strata=label_permutations(units,100,np.random.default_rng(0),field='ccf_acronym',positive='CP',adjustment='label')
    np.testing.assert_array_equal(assignments[:,0],[1,0,1,0,1])
    for rows in strata:
        np.testing.assert_array_equal(assignments[rows].sum(axis=0),np.full(101,assignments[rows,0].sum()))
    assert np.any(assignments[:,1:]!=assignments[:,:1])
