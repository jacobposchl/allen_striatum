"""Regional latency on original pairs within a single uninterrupted probability run."""
import numpy as np
import pandas as pd

from .eligibility import get_inputs, read


def setup(tests, jobs):
    paths = get_inputs(jobs)
    assert set(paths) == {'eligibility'}
    tests.membership = read(paths['eligibility'])
    assert len(tests.membership) == 5196


def observations(s, tests):
    t = s.t
    g = tests.membership.loc[tests.membership.session.eq(s.name)].reset_index(drop=True)
    for key in ['stored_trial_index','id','valid','responded','rewarded','side','prior_response']:
        np.testing.assert_array_equal(g[key],t[key])
    for key in ['rt','cue','pL','pR','choice','precue_speed']:
        np.testing.assert_allclose(g[key],t[key],atol=1e-8)
    np.testing.assert_array_equal(g.block, tests.b)
    for key in ['base','base_anchor','base_mate','engagement','run','delay','foreperiod','past_ok']:
        t[key] = g[key]
    assert np.all(t.foreperiod >= t.delay)
    t['prior4_reward'] = (t.responded & t.rewarded.eq(1)).shift(2).rolling(4).mean()
    t['prior4_miss'] = (~t.responded).shift(2).rolling(4).mean()
    t['start_delay'] = t.foreperiod-t.delay
    t['wait_log'] = np.log1p(t.start_delay)
    t['delay_log'] = np.log1p(t.delay)
    t['speed_log'] = np.log1p(t.precue_speed)
    anchor = t.base & t.base_anchor
    mate = np.where(anchor,t.base_mate,np.arange(len(t))).astype(int)
    i = np.flatnonzero(anchor)
    j = mate[i]
    assert (j >= 0).all() and len(set([*i,*j])) == 2*len(i)
    assert (t.base_mate.values[j] == i).all() and t.base.sum() == 2*len(i)
    assert np.all(t.side.values[i] == t.side.values[j]) and np.all(tests.b[i] == tests.b[j])
    assert t.rt.iloc[i].between(.1,.2,inclusive='left').all() and t.rt.iloc[j].ge(.2).all()
    t['shared'] = anchor & t.engagement & t.engagement.values[mate]
    t['same_run'] = anchor & t.run.eq(t.run.values[mate])
    t['context'] = t.same_run & t.past_ok & t.past_ok.values[mate]
    a = s.units.region.eq('ACB').values
    stable = (s.units.drift_ptp.le(s.units.drift_ptp.median()) & s.units.rate_change.le(.5)).values
    left, right = a & stable, ~a & stable
    if min(left.sum(),right.sum()) >= 3:
        tests.groups.append(('stable_difference', left/left.sum()-right/right.sum()))
    return anchor, mate


def covariates(s):
    return ['elapsed','wait_log','delay_log','prior_reward','prior_ipsi','prior4_reward','prior4_miss']


def outcomes(s):
    t = s.t
    pre = s.hz(t.cue,-.2,0.)
    post = s.hz(t.cue,0.,.1)
    return dict(adjusted=post-pre, earlier_change=pre-s.hz(t.cue,-.4,-.2), absolute_pre=pre,
                absolute_post=post)


def run(s, tests):
    t = s.t
    anchor, mate = observations(s,tests)

    def diff(x):
        return np.asarray(x)-np.asarray(x)[mate]

    cols = covariates(s)
    adjust = [diff(t[c]) for c in cols]
    measurements = outcomes(s)
    y = diff(measurements['adjusted'])
    for name, mask in [('original',anchor), ('one_run',t.same_run), ('complete',t.context), ('shared',t.shared)]:
        entry = dict(session=s.name,mouse=s.mouse,subset=name,pairs=mask.sum(),
                     blocks=len(set(tests.b[mask])), running=s.speed is not None)
        if mask.any():
            for c in ['foreperiod','delay','start_delay','prior_reward','prior_ipsi','prior4_reward',
                      'prior4_miss','elapsed','rewarded','rt','precue_speed','pL','pR']:
                d = diff(t[c])[mask]
                entry[c] = np.nanmean(d) if np.isfinite(d).any() else np.nan
                if c in ('foreperiod','delay','elapsed'):
                    entry['abs_'+c] = np.mean(abs(d))
        tests.balance.append(entry)
    tests.test('restricted',y,t.context)
    for name, values in measurements.items():
        tests.test(name,diff(values),t.context,adjust=adjust)
    if s.speed is not None:
        tests.test('running',y,t.context,adjust=adjust+[diff(t.speed_log)])
    # The other endpoint selected on response presence. This comparison is retrospective.
    tests.test('joint_pairs',y,t.shared)
