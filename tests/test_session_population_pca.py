"""Selection, clock coverage, and population-PCA invariants."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.data.task import selected_units
from src.data.unit_filters import unit_filter_mask
from src.experiments.tuning.session_population_pca import (
    binned_trial_rates, trial_bin_grid, trial_coverage, fit_population_pca,
)


def test_shared_defaults_remove_noise_failed_qc_and_missing_drift():
    units = pd.DataFrame(dict(decoder_label=['sua', 'mua', 'noise', 'sua', 'mua', 'sua'],
                              default_qc=[False, False, True, True, True, True],
                              default_qc_behavior=[True, 'true', True, False, True, pd.NA],
                              drift_ptp=[1., 900., 1., 1., np.nan, 1.],
                              ccf_acronym=['CP', 'ACB', 'CP', 'CP', 'CP', 'CP']))
    np.testing.assert_array_equal(unit_filter_mask(units), [True, True, False, False, False, False])
    audit, selected = selected_units(SimpleNamespace(units=units))
    assert len(selected) == 2 and audit.included.sum() == 2
    # Large drift is allowed: this is a nonmissing-metric filter only.
    assert selected.drift_ptp.max() == 900
    _, overridden = selected_units(SimpleNamespace(units=units),
                                    unit_filters={'require_default_qc': False, 'require_drift_ptp': False})
    assert len(overridden) == 5
    _, region = selected_units(SimpleNamespace(units=units), regions=['ACB'])
    assert len(region) == 1
    np.testing.assert_array_equal(unit_filter_mask(units, {'qc_field': 'default_qc'}),
                                  [False, False, False, True, False, True])


def test_missing_required_metadata_fails_instead_of_silently_including_units():
    units = pd.DataFrame(dict(decoder_label=['sua'], default_qc=[True]))
    try:
        unit_filter_mask(units)
    except ValueError as error:
        assert 'drift_ptp' in str(error)
    else:
        raise AssertionError('Missing quality column was silently accepted')


def test_shared_regions_exclude_other_and_missing_anatomy_with_explicit_overrides():
    units = pd.DataFrame(dict(decoder_label=['sua'] * 5,
                              default_qc_behavior=[True] * 5, drift_ptp=[1.] * 5,
                              ccf_acronym=['CP', 'ACB', 'GPe', None, 'unknown']))
    np.testing.assert_array_equal(unit_filter_mask(units), [True, True, False, False, False])
    _, selected = selected_units(SimpleNamespace(units=units))
    assert selected.ccf_acronym.tolist() == ['CP', 'ACB']
    np.testing.assert_array_equal(unit_filter_mask(units, {'regions': ['GPe']}),
                                  [False, False, True, False, False])
    assert unit_filter_mask(units, {'regions': None}).all()
    try:
        unit_filter_mask(units.drop(columns='ccf_acronym'))
    except ValueError as error:
        assert 'ccf_acronym' in str(error)
    else:
        raise AssertionError('Missing anatomy column was silently accepted')


def test_missing_behavior_qc_does_not_fall_back_to_original_qc():
    units = pd.DataFrame(dict(decoder_label=['sua'], default_qc=[True], drift_ptp=[1.]))
    try:
        unit_filter_mask(units)
    except ValueError as error:
        assert 'default_qc_behavior' in str(error)
    else:
        raise AssertionError('Missing behavior QC silently used original QC')


def test_variable_trials_keep_full_bins_and_exclude_tails_and_intertrial_spikes():
    left, right, offsets = trial_bin_grid([1., 5.], [2.2, 7.], .5)
    np.testing.assert_array_equal(offsets, [0, 2, 6])
    np.testing.assert_array_equal(left, [1., 1.5, 5., 5.5, 6., 6.5])
    spikes = np.array([1., 1.5, 2., 2.1, 4., 5., 5.5, 6., 6.5, 7.])
    rates = binned_trial_rates([spikes], left, right)
    np.testing.assert_array_equal(rates[:,0], [2.]*6)
    result = trial_coverage(np.array([1., 1.5, 3., 4.]),np.array([2., 3.5, 4., 5.]),
                            np.array([[0., 2.], [3., 5.]]))
    np.testing.assert_array_equal(result, [True, False, True, True])


def test_exact_bin_multiples_survive_floating_point_and_weight_by_time():
    left, right, offsets = trial_bin_grid([10., 20.], [10.3, 20.7], .1)
    np.testing.assert_array_equal(offsets, [0,3,10])
    # Every bin gets equal weight; the longer trial contributes seven of ten rows.
    rates = np.r_[np.zeros((3,2)),np.ones((7,2))*10]
    model, scores, active, center, spread, scale = fit_population_pca(rates)
    np.testing.assert_allclose(center,[7.,7.])


def test_pca_recovers_population_subspace_and_is_invariant_to_unit_gain():
    rng = np.random.default_rng(9)
    latent = rng.normal(size=(60, 10, 2))
    rates = latent @ rng.normal(size=(2, 8)) + 20
    rates = np.concatenate([rates, np.ones((60, 10, 1))*4], axis=-1)
    model, scores, active, center, spread, scale = fit_population_pca(rates)
    assert active.sum() == 8 and not active[-1]
    np.testing.assert_allclose(model.explained_variance_ratio_[:2].sum(), 1, atol=1e-12)
    standardized = (rates[..., active]-center[active])/scale
    np.testing.assert_allclose(scores @ model.components_ + model.mean_, standardized, atol=1e-10)
    gains = np.arange(1, 10)*10.
    other, other_scores, *_ = fit_population_pca(rates*gains)
    np.testing.assert_allclose(other.explained_variance_ratio_, model.explained_variance_ratio_, atol=1e-10)
    # Signs are arbitrary; the observation-space inner products must agree.
    left, right = scores.reshape(-1, 8)[:30], other_scores.reshape(-1, 8)[:30]
    np.testing.assert_allclose(left @ left.T, right @ right.T, atol=1e-10)
