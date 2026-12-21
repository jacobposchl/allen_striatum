"""Responded trials and misses within block and uninterrupted baiting schedule."""
import numpy as np
import pandas as pd

from .context import covariates, observations, outcomes, setup


def run(s, tests):
    t = s.t
    _, mate = observations(s,tests)
    y = outcomes(s)
    base = t.engagement.copy()
    if s.speed is not None:
        base &= t.precue_speed.notna()
    assert t.past_ok[base].all()
    use = base.copy()
    # Work in the actual recording, never join noncontiguous reoccurrences of a schedule.
    cells = t.groupby([tests.b,'run']).ngroup()
    counts = t.loc[base].groupby(cells).responded.agg(['size','sum'])
    good = counts.index[(counts['sum'] >= 2) & counts['size'].gt(counts['sum'])]
    use &= cells.isin(good)
    t['cell'] = cells

    # Keep both arms of an existing pair or neither and add misses in these blocks only.
    pair = (t.shared & base & base.values[mate]).to_numpy()
    members = pair.copy()
    members[mate[pair]] = True
    ok = np.intersect1d(tests.b[members],tests.b[base & ~t.responded])
    joint = (members | (base & ~t.responded)) & np.isin(tests.b,ok)
    t['balance_fast'] = np.where(t.responded, np.where(t.base_anchor,.5,-.5),0.)
    assert t.loc[joint,'balance_fast'].sum() == 0
    cols = covariates(s)+['prior_response']
    if s.speed is not None:
        cols += ['speed_log']
    adjust = [t[c] for c in cols]
    for name, mask, strata in [('one_run',use,cells.to_numpy()), ('joint',joint,tests.b)]:
        levels = np.unique(strata[mask])
        fixed = [strata == level for level in levels[1:]]
        case, control = mask & t.responded, mask & ~t.responded
        row = dict(session=s.name, mouse=s.mouse, subset=name, initial=t.engagement.sum(),
                   choices=case.sum(), misses=control.sum(), strata=len(levels),
                   blocks=len(set(tests.b[mask])), speed=s.speed is not None)
        if levels.size:
            groups = t[mask].groupby(strata[mask])
            # Raw between-arm differences and exact cell centered differences.
            for c in ['foreperiod','delay','prior_reward','prior_response','prior4_reward',
                      'prior4_miss','elapsed','pL','pR']:
                row[c] = t.loc[case,c].mean()-t.loc[control,c].mean()
                x = t.loc[mask,'responded'].astype(float)-groups.responded.transform('mean')
                row['local_'+c] = (x*t.loc[mask,c]).sum()/(x*x).sum()
        tests.balance.append(row)
        if name == 'one_run':
            tests.test('restricted',y['adjusted'],use,t.responded,fixed)
            for key, value in y.items():
                tests.test(key,value,use,t.responded,adjust+fixed,purge=5)
        else:
            tests.test('joint_pairs',y['adjusted'],joint,t.responded,
                       [t.balance_fast]+adjust+fixed,purge=5)
