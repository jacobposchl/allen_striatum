"""Regional choice latency controls for historical annotations and early contact patterns."""
import numpy as np
import pandas as pd

from . import regional
from .anchors import read
from .observations import contacts
from .paired import paired


def coverage(s, tests):
    u = s.units
    date = s.name[:17]
    historical = date in ['745502_2024-12-10', '754313_2025-03-31']
    if historical:
        source = read(tests, date, 'units').set_index('global_unit_id')
        assert source.index.is_unique
        old = source.reindex(u.global_unit_id)
        common = old.ccf_acronym.notna().to_numpy()
        same = common & (old.ccf_acronym.to_numpy() == u.region.to_numpy())
        u['previous_region'] = old.ccf_acronym.to_numpy()
        for k in ['ccf_ml', 'ccf_ap', 'ccf_dv']:
            u['previous_'+k] = old[k].to_numpy()
        tests.extra.setdefault('versions', []).append(pd.DataFrame([dict(
            session=s.name, current=len(u), old=len(source),
            shared=common.sum(), same=same.sum(), changed=(common & ~same).sum(),
            old_acb_now_cp=(u.previous_region.eq('ACB') & u.region.eq('CP')).sum(),
            old_cp_now_acb=(u.previous_region.eq('CP') & u.region.eq('ACB')).sum())]))
    for key in ['exclude_both', 'unchanged']:
        mask = np.ones(len(u), bool)
        if historical:
            mask = same if key == 'unchanged' else np.zeros(len(u), bool)
        a, c = [u.region.eq(name).to_numpy() & mask for name in ('ACB', 'CP')]
        if min(a.sum(), c.sum()) >= 3:
            tests.groups.append((key, a/a.sum()-c/c.sum()))


def motor_pairs(s, tests, keep, x):
    t = s.t
    t['next_gap'] = np.nan
    t['n400'] = contacts(s.licks, t.choice, t.choice+.4)
    for side, train in enumerate(s.sides):
        rows = np.flatnonzero(keep & t.side.eq(side))
        next_index = np.searchsorted(train, t.choice.iloc[rows], side='right')
        ok = next_index < len(train)
        t.loc[rows[ok], 'next_gap'] = train[next_index[ok]]-t.choice.iloc[rows[ok]].to_numpy()
    side_count = sum(contacts(train, t.choice, t.choice+.4)*t.side.eq(i)
                     for i, train in enumerate(s.sides))
    eligible = (keep & t.next_gap.between(.06, .25) & t.n400.eq(side_count) &
                s.support(t.cue-1., t.choice+.4) & t.choice.add(.4).le(t.stop_time))
    edges = []
    for i in np.flatnonzero(eligible & t.rt.lt(.2)):
        candidates = (eligible & (tests.b == tests.b[i]) & t.side.eq(t.side.iloc[i]) &
                      t.rewarded.eq(t.rewarded.iloc[i]) & t.rt.ge(.2) &
                      t.next_gap.sub(t.next_gap.iloc[i]).abs().le(.030) &
                      t.n400.sub(t.n400.iloc[i]).abs().le(1))
        for j in np.flatnonzero(candidates):
            cost = np.linalg.norm(np.r_[x[i]-x[j], (t.next_gap.iloc[i]-t.next_gap.iloc[j])/.03,
                                        t.n400.iloc[i]-t.n400.iloc[j]])
            edges.append((cost, i, j, t.cue.iloc[i], t.cue.iloc[j]))
    ok, _, diff, hz = paired(s, tests, 'motor', edges)
    if ok.any():
        for col in ['next_gap', 'n400', 'rewarded', 'rt']:
            values = diff(t[col].to_numpy())[ok]
            tests.balance[-1][col] = values.mean()
            tests.balance[-1][col+'_abs'] = abs(values).mean()
        assert tests.balance[-1]['rewarded_abs'] == 0
    y = hz(0., .1)-hz(-.2, 0.)
    tests.test('motor', y, ok)
    tests.test('motor_reward', y, ok & t.rewarded.eq(1))
    tests.test('motor_omit', y, ok & t.rewarded.eq(0))
    tests.test('motor_before', hz(-.2, 0.)-hz(-.4, -.2), ok)


def continuous(s, tests, keep):
    t = s.t
    edges = []
    for _, g in t[keep & t.rt.lt(.4)].groupby(['side', t.stored_trial_index//tests.block]):
        order = g.rt.sort_values().index.to_numpy()
        for i, j in zip(order[:len(order)//2], order[::-1]):
            delta = t.rt.iloc[j]-t.rt.iloc[i]
            if delta >= .025:
                edges.append((delta, i, j, t.cue.iloc[i], t.cue.iloc[j]))
    ok, _, diff, hz = paired(s, tests, 'continuous', edges)
    if not ok.any():
        return
    d = -diff(t.rt.to_numpy())/.1
    # Through-origin paired slope per 100 ms faster, with fixed behavioral weights.
    w = d/np.mean(d[ok]**2)
    assert np.all(d[ok] >= .25-1e-8)
    y = hz(0., .1)-hz(-.2, 0.)
    np.testing.assert_allclose((y*w[:, None])[ok].mean(0),
                               np.linalg.lstsq(d[ok, None], y[ok], rcond=None)[0][0], atol=1e-10)
    tests.test('continuous', y*w[:, None], ok)
    tests.test('continuous_early', hz(-.1, 0.)*w[:, None], ok)
    tests.test('continuous_post', hz(0., .1)*w[:, None], ok)


def run(s, tests):
    coverage(s, tests)
    t = s.t
    keep, x = regional.eligible(s)
    ok, _, diff, hz = regional.match(s, tests, keep, x, 'base', .1, .2)
    tests.test('base', hz(0., .1)-hz(-.2, 0.), ok)
    for k in range(-8, 4):
        tests.test('bin_'+str(k), hz(k/40, (k+1)/40), ok)
    tests.test('boundary', hz(0., .025)-hz(-.025, 0.), ok)
    tests.test('pretrend', hz(-.025, 0.)-hz(-.2, -.1), ok)
    tests.test('later_change', hz(.05, .1)-hz(-.025, 0.), ok)
    motor_pairs(s, tests, keep, x)
    continuous(s, tests, keep)
