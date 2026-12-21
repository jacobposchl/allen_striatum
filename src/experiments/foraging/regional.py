"""Within-recording ACB minus CP contrasts on identical fast and slow trial pairs."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .observations import contacts, measure_speed
from .paired import paired


def subsets(s, tests):
    u, t = s.units, s.t
    ref = t.valid & t.precue_licks.eq(0) & s.support(t.cue-1., t.cue)
    # Early pre-cue reference, outside both windows of the main endpoint.
    u['reference_hz'] = s.hz(t.cue, -1., -.6)[ref].mean(axis=0)
    a, c = [u.region.eq(x).to_numpy() for x in ('ACB', 'CP')]
    v = u.sorting.eq('sua').to_numpy()
    stable = (u.drift_ptp.le(u.drift_ptp.median()) & u.rate_change.le(.5)).to_numpy()
    left, right = np.flatnonzero(a), np.flatnonzero(c)
    rate = np.log2(.2+u.reference_hz.to_numpy())
    dist = abs(rate[left, None]-rate[None, right])
    ok = (v[left, None] == v[None, right]) & (dist <= .5)
    i, j = linear_sum_assignment(np.where(ok, dist, 1e5))
    use = ok[i, j]
    keep = np.zeros(len(u), bool)
    keep[left[i[use]]] = keep[right[j[use]]] = True
    u['rate_pair'] = -1
    u.loc[u.index[left[i[use]]], 'rate_pair'] = np.arange(use.sum())
    u.loc[u.index[right[j[use]]], 'rate_pair'] = np.arange(use.sum())
    for name, mask in [('rate_matched', keep), ('single_only', v), ('stable_only', stable),
                       ('multi_only', ~v), ('untagged', u.label.eq('Unlabeled').to_numpy())]:
        x, y = mask & a, mask & c
        if min(x.sum(), y.sum()) >= 3:
            tests.groups.append((name, x/x.sum()-y/y.sum()))
    tests.extra.setdefault('sampling', []).append(pd.DataFrame([dict(
        session=s.name, acb=int(a.sum()), cp=int(c.sum()), pairs=int(use.sum()),
        acb_hz=u.reference_hz[a & keep].mean(), cp_hz=u.reference_hz[c & keep].mean(),
        matched_sua=int((a & keep & v).sum()), left=int(s.ipsi == 0))]))


def eligible(s):
    t = s.t
    t['foreperiod'] = t.cue-t.start_time
    keep = (t.valid & t.prior_response & t.responded & t.rt.ge(.1) & t.foreperiod.ge(1.) &
            (contacts(s.licks, t.cue-1., t.choice) == 0) & s.support(t.cue-1., t.choice))
    features = [np.log1p(t.foreperiod)*2, t.pL, t.pR, t.prior_ipsi, t.prior_reward, t.stored_trial_index/20]
    if s.speed is not None:
        keep &= t.precue_speed.notna()
        features.append(np.log1p(t.precue_speed))
    return keep, np.column_stack(features)


def match(s, tests, keep, x, name, lower, split):
    t = s.t
    edges = []
    for i in np.flatnonzero(keep & t.rt.ge(lower) & t.rt.lt(split)):
        available = keep & t.rt.ge(split) & t.side.eq(t.side.iloc[i]) & (tests.b == tests.b[i])
        if name == 'strict':
            available &= (t.prior_reward.eq(t.prior_reward.iloc[i]) &
                          t.foreperiod.sub(t.foreperiod.iloc[i]).abs().le(1.))
        for j in np.flatnonzero(available):
            edges.append((np.linalg.norm(x[i]-x[j]), i, j, t.cue.iloc[i], t.cue.iloc[j]))
    return paired(s, tests, name, edges)


def run(s, tests):
    subsets(s, tests)
    t = s.t
    keep, x = eligible(s)
    for name, lower, split in [('base', .1, .2), ('strict', .1, .2), ('later', .15, .2), ('remote', .2, .3)]:
        ok, event, diff, hz = match(s, tests, keep, x, name, lower, split)
        if ok.any():
            tests.balance[-1].update(foreperiod=diff(t.foreperiod.to_numpy())[ok].mean(),
                                     abs_gap=abs(diff(t.foreperiod.to_numpy())[ok]).mean(),
                                     prev_reward=diff(t.prior_reward.to_numpy())[ok].mean(),
                                     rt=diff(t.rt.to_numpy())[ok].mean())
        pre = hz(-.2, 0.)
        change = hz(0., .1)-pre
        tests.test(name, change, ok)
        tests.test(name+'_lick', diff(s.hz(t.choice, -.1, 0.))-pre, ok)
        if name != 'base':
            continue
        tests.test('first50', hz(0., .05)-pre, ok)
        tests.test('second50', hz(.05, .1)-pre, ok)
        tests.test('acceleration', hz(.05, .1)-hz(0., .05), ok)
        tests.test('before', pre-hz(-.4, -.2), ok)
        tests.test('contact_post', diff(s.hz(t.choice, 0., .1))-pre, ok)
        tests.test('reference_scaled', change*(10./(1+s.units.reference_hz.to_numpy())), ok)
        tests.test('ipsi', change, ok & t.ipsi.eq(1),)
        tests.test('contra', change, ok & t.ipsi.eq(0))
        adjust = [diff(t.foreperiod.to_numpy()), diff(t.pL.to_numpy()), diff(t.pR.to_numpy()),
                  diff(t.prior_reward.to_numpy()), diff(t.prior_ipsi.to_numpy())]
        tests.test('behavior', change, ok, adjust=adjust)
        if s.speed is not None:
            shift = np.log1p(measure_speed(s.speed, event, event+.1))
            shift -= np.log1p(measure_speed(s.speed, event-.2, event))
            tests.test('speed', change, ok, adjust=adjust+[diff(shift)])
