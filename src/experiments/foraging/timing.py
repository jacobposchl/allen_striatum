"""Does choice-locked asymmetry shift after controlling how bouts change?"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .observations import measure_speed


def balance(t, keep, speed):
    """Match early/late within side and outcome, without inspecting spikes."""
    columns = [t.rt/.10, t.duration/.25, t['count']/2.]
    if speed:
        columns.append(np.log1p(t.choice_speed)/.7)
    x = np.column_stack(columns)
    ids = np.full(len(t), -1, dtype=int)
    pair = 0
    for condition in range(4):
        valid = keep & t.condition.eq(condition) & np.isfinite(x).all(axis=1)
        a, b = [np.flatnonzero(valid & t.late.eq(i)) for i in range(2)]
        if not len(a) or not len(b):
            continue
        good = cdist(x[a], x[b], 'chebyshev') <= 1.
        cost = np.where(good, cdist(x[a], x[b]), 1e5)
        i, j = linear_sum_assignment(cost)
        for l, r in zip(i, j):
            if good[l, r]:
                ids[a[l]] = ids[b[r]] = pair
                pair += 1
    return ids


def run(s, tests):
    t = s.t
    choice = s.hz(t.choice, 0, .2) - s.hz(t.choice, -.2, 0)
    offset = s.hz(t.offset, 0, .2) - s.hz(t.offset, -.2, 0)
    cue = s.hz(t.cue, 0, .2) - s.hz(t.cue, -.2, 0)
    speed = s.speed is not None
    t['offset_speed'] = measure_speed(s.speed, t.offset-.2, t.offset+.2)
    keep = t.isolated & t.prior_valid
    if speed:
        keep &= t.choice_speed.notna()
    cells = pd.crosstab(t.condition[keep], t.late[keep]).reindex(index=range(4), columns=[0, 1], fill_value=0)
    keep &= t.condition.isin(cells.index[cells.min(axis=1) >= 8])
    t['pair'] = balance(t, keep, speed)
    design = [t.ipsi, t.rewarded, t.ipsi*t.rewarded, np.log1p(t.rt), np.log1p(t.duration),
              np.log1p(t['count']), t.pL, t.pR, t.prior_ipsi, t.prior_reward, t.prior_response]
    adjusted = design + ([np.log1p(t.choice_speed)] if speed else [])
    tests.test('choice', choice, keep, t.late, adjusted, purge=1)
    tests.test('raw', choice, keep, t.late)
    tests.test('no_speed', choice, keep, t.late, design, purge=1)
    tests.test('matched', choice, t.pair.ge(0), t.late)
    tests.test('cue', cue, keep, t.late, adjusted, purge=1)
    tests.test('offset', offset, keep, t.late, adjusted, purge=1)
    long = keep & t.duration.ge(.6)
    long_design = adjusted + ([np.log1p(t.offset_speed)] if speed else [])
    tests.test('long_choice', choice, long, t.late, long_design, purge=1)
    tests.test('long_offset', offset, long, t.late, long_design, purge=1)
    # Distinguish drift in response magnitude from changes in relative timing.
    post = s.hz(t.choice, 0, .2)
    pre = s.hz(t.choice, -.2, 0)
    total = post + pre
    asymmetry = np.divide(choice, total, out=np.zeros_like(choice), where=total > 0)
    tests.test('normalized', asymmetry, keep, t.late, adjusted, purge=1)
    tests.test('pre', pre, keep, t.late, adjusted, purge=1)
    tests.test('post', post, keep, t.late, adjusted, purge=1)
    tests.test('precue_control', s.hz(t.cue, -.1, 0)-s.hz(t.cue, -.2, -.1),
               keep, t.late, adjusted, purge=1)
    for k in range(4):
        tests.test('condition_'+str(k), choice, keep & t.condition.eq(k), t.late, adjusted[3:], purge=1)
    for i, group in enumerate([keep, t.pair.ge(0)]):
        g = t.loc[group].groupby(['late', 'condition'])
        diag = g[['rt', 'duration', 'count', 'choice_speed']].mean()
        diag['n'] = g.size()
        diag['set'] = ['included', 'matched'][i]
        diag['session'] = s.name
        tests.balance.append(diag.reset_index())
