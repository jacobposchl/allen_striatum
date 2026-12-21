"""Preflight checks and independent comparisons with the original eligibility audit."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .consumption import interior
from .contrasts import Contrasts, mouse_p, score
from .observations import contacts, covered, measure_speed
from .timing import balance


REFERENCE = Path('/home/jposchl/allen_striatum/results/experiments')


def check_reference(units, metadata):
    qc_path = REFERENCE/'behavior_quality_recovery/unit_behavior_quality.csv'
    trials_path = REFERENCE/'behavior_annotations/session_summary.csv'
    files = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (qc_path, trials_path)}
    saved = pd.read_csv(qc_path)
    saved = saved[saved.behavior_eligible.eq(True) & saved.ccf_acronym.isin(['CP', 'ACB'])]
    assert saved.global_unit_id.is_unique
    assert set(saved.global_unit_id) == set(units.global_unit_id)
    aligned = saved.set_index('global_unit_id').loc[units.global_unit_id]
    for a, b in [('ccf_acronym', 'region'), ('decoder_label', 'sorting'), ('label', 'label'),
                 ('recording_file', 'session')]:
        np.testing.assert_array_equal(aligned[a].to_numpy(), units[b].to_numpy())
    np.testing.assert_allclose(aligned.drift_ptp, units.drift_ptp)
    summary = pd.read_csv(trials_path).set_index('recording')
    assert len(summary) == len(metadata) and summary.index.is_unique
    for meta in metadata:
        old = summary.loc[Path(meta['file']).stem]
        assert meta['identity'] == old.source_identity
        assert (meta['trials'], meta['choices'], meta['rewards']) == (
            old.trials, old.responded_trials, old.rewarded_trials)
    return files


def self_test():
    rng = np.random.default_rng(34)
    z = rng.normal(size=(400, 2))
    x = rng.integers(0, 2, size=400).astype(float)
    y = z @ rng.normal(size=(2, 5)) + x[:, None]*np.arange(5) + 3
    np.testing.assert_allclose(score(y, x, z).sum(axis=0), np.arange(5), atol=1e-10)
    assert score(y, x, x[:, None]) is None
    assert score(y, x*0, z) is None
    assert mouse_p(np.ones(4)) == .125
    assert mouse_p(np.array([-1., 1.])) == 1
    assert contacts(np.array([.1, .2, .3]), .1, .3) == 2
    assert not covered([[0., 1.], [1.5, 3.]], np.array([.5]), np.array([2.]))[0]
    assert np.isnan(measure_speed(None, [0.], [1.])[0])
    assert np.isnan(measure_speed((np.array([0., .8]), np.ones(2)), [0.], [1.])[0])
    assert np.isnan(interior(np.array([0., .1, .2, .3, .4]), 0., .4))
    assert interior(np.arange(11)/8, 0., 1.25) == .625
    t = pd.DataFrame(dict(rt=[.1, .2, .1, .7], duration=1., count=6,
                          condition=[0, 1, 0, 1], late=[0, 0, 1, 1]))
    np.testing.assert_array_equal(balance(t, t.rt.gt(0), False), [0, -1, 0, -1])
    tests = Contrasts(2, 20, 99)
    u = pd.DataFrame(dict(global_unit_id=range(5), sorting='sua', region='CP', drift_ptp=1., rate_change=.1))
    t = pd.DataFrame(dict(stored_trial_index=np.arange(len(x))))
    tests.start(SimpleNamespace(t=t, units=u, mouse='synthetic', name='test'))
    tests.test('known', y, np.ones(len(x), bool), x, z.T, purge=2)
    a = tests.summarize()['summary'].query("group == 'CP'").set_index('metric')
    np.testing.assert_allclose(a.loc[['signed_hz', 'product_hz2'], 'effect'], [2., 6.])
