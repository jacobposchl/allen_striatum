"""Held-out stopping contrasts along a within-recording consumption modulation gradient."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .paired import paired
from .stopping import opportunities


def weights(train, use, binary=False):
    low, high = use & (train < 0), use & (train > 0)
    if binary:
        if min(low.sum(), high.sum()) < 3:
            return None
        return low/low.sum()-high/high.sum()
    if use.sum() < 6:
        return None
    rank = (rankdata(-train[use])-1)/(use.sum()-1)
    residual = rank-rank.mean()
    if np.dot(residual, residual) < .1:
        return None
    w = np.zeros(len(train))
    w[use] = residual/(residual @ residual)
    assert abs(w.sum()) < 1e-9 and abs(w[use] @ rank - 1) < 1e-9
    return w


def run(s, tests):
    t = s.t
    valid, _, _, hz = paired(s, tests, 'stop', opportunities(s, tests.b))
    long = t.isolated & t.duration.ge(1.1) & t.rewarded.eq(1) & t.precue_licks.eq(0)
    train_y = s.hz(t.onset, .5, .9)-s.hz(t.cue, -.45, -.05)
    pre, post, early = hz(-.25, -.05), hz(.05, .25), hz(-.45, -.25)
    units = s.units
    acb, cp = units.region.eq('ACB').to_numpy(), units.region.eq('CP').to_numpy()
    if acb.sum() < 6:
        return
    sua = units.sorting.eq('sua').to_numpy()
    stable = (units.drift_ptp.le(units.drift_ptp.median()) & units.rate_change.le(.5)).to_numpy()
    data = {name: np.full(pre.shape, np.nan) for name in
            ['trend', 'before', 'after', 'prior_trend', 'binary', 'single', 'stable', 'region_delta']}
    training = []
    for b in np.unique(tests.b[valid]):
        fit = long & (abs(tests.b-b) >= 2)
        test = valid & (tests.b == b)
        if fit.sum() < 20 or len(np.unique(tests.b[fit])) < 6:
            continue
        delta = train_y[fit].mean(axis=0)
        training.append(delta)
        tests.extra.setdefault('rank_assignment', []).append(
            units[['global_unit_id']].assign(session=s.name, block=b, train=int(fit.sum()),
                                            pairs=int(test.sum()), delta=delta,
                                            test_change=(post[test]-pre[test]).mean(axis=0)))
        w = weights(delta, acb)
        other = weights(delta, cp)
        for name, y, coef in [('trend', post-pre, w), ('before', pre, w), ('after', post, w),
                              ('prior_trend', pre-early, w), ('binary', post-pre, weights(delta, acb, True)),
                              ('single', post-pre, weights(delta, acb & sua)),
                              ('stable', post-pre, weights(delta, acb & stable)),
                              ('region_delta', post-pre, w-other if other is not None else None)]:
            if coef is None:
                continue
            # The ACB-average coefficient equals the pairwise rank slope. Preserve per-unit
            # contributions for direct reconstruction. For the regional difference save the
            # common pairwise contrast instead, since it includes units outside ACB.
            if name == 'region_delta':
                data[name][test] = (y[test] @ coef)[:, None]
            else:
                data[name][test] = y[test] * (coef*acb.sum())[None, :]
    if not training:
        return
    frequency = (np.stack(training) < 0).mean(axis=0)
    units['fraction_suppressed'] = frequency
    tests.balance[-1].update(acb=int(acb.sum()), consistent=int((acb & np.isin(frequency, [0, 1])).sum()),
                             assigned_pairs=int(np.isfinite(data['trend'][:, 0]).sum()))
    tests.groups = [('ACB', acb/acb.sum())]
    for name, matrix in data.items():
        tests.test(name, matrix, valid)
