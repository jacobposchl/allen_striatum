import numpy as np
from src.experiments.responses.dunl_shape_laterality import hemisphere_labels, matched_curve_terms
from src.experiments.responses.dunl_shape_biology import full_curve_statistics


def test_hemisphere_mapping_and_ambiguous_coordinates():
    assert list(hemisphere_labels([4000,7400],5700)) == ['Left','Right']
    for ml in [[np.nan], [5700]]:
        try:
            hemisphere_labels(ml,5700)
        except ValueError:
            pass
        else:
            raise AssertionError('Ambiguous coordinates accepted')


def test_signed_curves_match_magnitude_and_flip_with_choice():
    rng=np.random.default_rng(1)
    curves=rng.normal(size=(3,12,8))
    valid=np.ones((3,12)); valid[0,1]=0
    assignments=np.tile([0.,1.],6)[:,None]
    strata=np.repeat([0,1],6)
    centered,denominator=matched_curve_terms(curves,valid,assignments,strata)
    beta=np.einsum('unt,np->utp',centered,assignments)/denominator[:,None,:]
    magnitude=full_curve_statistics(curves,valid,assignments,strata)
    np.testing.assert_allclose(np.sqrt((beta**2).mean(axis=1)),magnitude)
    flipped,flip_denominator=matched_curve_terms(curves,valid,1-assignments,strata)
    flip_beta=np.einsum('unt,np->utp',flipped,1-assignments)/flip_denominator[:,None,:]
    np.testing.assert_allclose(flip_beta,-beta,atol=1e-12)
