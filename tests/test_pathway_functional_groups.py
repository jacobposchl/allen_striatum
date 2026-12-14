import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.experiments.responses.pathway_functional_groups import matched_strata, compare, wilson


def test_matching_removes_between_recording_composition_confound():
    rows = []
    for recording, high, n1, n2 in [('a', 0, 20, 2), ('b', 1, 2, 20)]:
        for label, count in [('D1', n1), ('D2', n2)]:
            rows.extend(dict(animal=1, recording_file=recording, ccf_acronym='CP', label=label, value=high)
                        for _ in range(count))
    table = pd.DataFrame(rows)
    raw = table.groupby('label').value.mean()
    assert raw.D2 - raw.D1 > .8
    cfg = OmegaConf.create(dict(permutations=1000, bootstrap_repeats=200))
    result, _, _ = compare(table, 'value', True, ['recording_file', 'ccf_acronym'], cfg, 3)
    assert result['effect'] == 0 and result['permutation_p'] == 1
    assert result['ci_low'] < 0 < result['ci_high']


def test_strata_balance_animals_and_exclude_unpaired_regions():
    rows = []
    for animal, recordings in [(1, ['a', 'b']), (2, ['c'])]:
        for recording in recordings:
            for label in ['D1', 'D2']:
                rows.append(dict(animal=animal, recording_file=recording, ccf_acronym='CP', label=label, value=1.))
    rows.append(dict(animal=2, recording_file='c', ccf_acronym='ACB', label='D1', value=0.))
    groups = matched_strata(pd.DataFrame(rows), 'value', ['recording_file', 'ccf_acronym'])
    assert len(groups) == 3
    np.testing.assert_allclose(sum(g['weight'] for g in groups), 1.)
    np.testing.assert_allclose(sum(g['weight'] for g in groups if g['animal'] == 1), .5)


def test_zero_events_do_not_imply_zero_uncertainty():
    low, high = wilson(0, 5)
    assert abs(low) < 1e-12 and high > .4
