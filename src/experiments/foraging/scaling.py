"""Does the stopping gradient survive training-rate and high-leverage controls?"""
import numpy as np
from scipy.stats import rankdata

from .gradient import weights
from .paired import paired
from .stopping import opportunities


def partial(delta, rate, use):
    if use.sum() < 6:
        return None
    ranks = (rankdata(-delta[use])-1)/(use.sum()-1)
    z = np.column_stack([np.ones(use.sum()), np.log1p(rate[use])])
    r = ranks-z@np.linalg.lstsq(z, ranks, rcond=1e-9)[0]
    if r @ r < .1 or np.max(r*r)/(r@r) > .6:
        return None
    w = np.zeros(len(use))
    w[use] = r/(r @ r)
    np.testing.assert_allclose(w[use] @ z, 0., atol=1e-8)
    assert abs(w[use] @ ranks - 1.) < 1e-8
    return w


def run(s, tests):
    t = s.t
    valid, _, _, hz = paired(s, tests, 'stop', opportunities(s, tests.b))
    long = t.isolated & t.duration.ge(1.1) & t.rewarded.eq(1) & t.precue_licks.eq(0)
    train_y = s.hz(t.onset, .5, .9)-s.hz(t.cue, -.45, -.05)
    rate_ok = t.valid & s.support(t.cue-1., t.cue+1.)
    rates = s.hz(t.cue, -1., 1.)
    pre, post, early = hz(-.25, -.05), hz(.05, .25), hz(-.45, -.25)
    acb, cp = [s.units.region.eq(x).to_numpy() for x in ('ACB', 'CP')]
    if acb.sum() < 6:
        return
    data = {name: np.full(pre.shape, np.nan) for name in
            ['partial', 'antecedent', 'trimmed', 'scaled_10', 'cp_partial', 'paired_delta']}
    for b in np.unique(tests.b[valid]):
        far = abs(tests.b-b) >= 2
        fit = long & far
        test = valid & (tests.b == b)
        if fit.sum() < 20 or len(np.unique(tests.b[fit])) < 6 or (far & rate_ok).sum() < 20:
            continue
        rate = rates[far & rate_ok].mean(axis=0)
        delta = train_y[fit].mean(axis=0)
        trim = acb & (rate <= np.quantile(rate[acb], .8))
        w = partial(delta, rate, acb)
        other = partial(delta, rate, cp)
        trend = weights(delta, acb)
        if trend is None:
            continue
        tests.extra.setdefault('training', []).append(
            s.units[['global_unit_id']].assign(session=s.name, block=b, rate=rate, delta=delta,
                                              trimmed=trim, partial_weight=np.nan if w is None else w))
        for name, y, coef in [('partial', post-pre, w), ('antecedent', pre-early, w),
                              ('trimmed', post-pre, weights(delta, trim)),
                              ('scaled_10', post-pre, trend*10/(1+rate)),
                              ('cp_partial', post-pre, other),
                              ('paired_delta', post-pre, w-other if w is not None and other is not None else None)]:
            if coef is not None:
                # Each CP or paired statistic is stored as the same scalar on all columns.
                data[name][test] = (y[test] @ coef)[:, None]
    tests.groups = [('ACB', acb/acb.sum())]
    for name, matrix in data.items():
        tests.test(name, matrix, valid)
