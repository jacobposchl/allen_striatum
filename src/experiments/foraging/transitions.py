"""Separate previous side, upcoming side and direction of change on the same quiet trials."""
import numpy as np
import pandas as pd

from .observations import contacts, measure_speed


def fixed(blocks, keep):
    b = np.unique(blocks[keep])
    return [blocks == i for i in b[1:]]


def cells(previous, upcoming, keep):
    return np.array([int((keep & previous.eq(p) & upcoming.eq(u)).sum())
                     for p in [0, 1] for u in [0, 1]])


def run(s, tests):
    t = s.t
    p, u = t.prior_ipsi, t.ipsi
    early, late = s.hz(t.cue, -1., -.5), s.hz(t.cue, -.5, 0.)
    ramp = late-early
    t['silent'] = contacts(s.licks, t.cue-1., t.cue) == 0
    recency = t.cue-t.offset.shift(1)
    twice = (t.valid & t.responded).shift(2, fill_value=False)
    history = [t.pL, t.pR, t.pL.shift(1), t.pR.shift(1), t.prior_reward, twice,
               t.ipsi.shift(2).where(twice, .5), t.rewarded.shift(2).where(twice, 0),
               np.log1p(t.prior_bout), np.log1p(recency.clip(lower=0)), t.elapsed]
    keep = (t.valid & t.prior_response & t.valid.shift(2, fill_value=False) & t.silent &
            recency.gt(1) & s.support(t.cue-1., t.cue) & t.prior_bout.notna())
    if s.speed is not None:
        t['earlier_speed'] = measure_speed(s.speed, t.cue-1., t.cue-.5)
        keep &= t.precue_speed.notna() & t.earlier_speed.notna()
        history += [np.log1p(t.precue_speed), np.log1p(t.earlier_speed)]
    x = keep & t.responded
    counts = cells(p, u, x)
    missing = keep & ~t.responded
    tests.balance.append(dict(session=s.name, cc=counts[0], ci=counts[1], ic=counts[2], ii=counts[3],
                              misses=int(missing.sum()), supported=bool(counts.min() >= 8)))
    for label, mask in [('all_with_history', keep), ('nonresponse', missing)]:
        tests.test(label, ramp, mask, p, history+fixed(tests.b, mask), purge=2)
    if counts.min() < 8:
        return
    # Coding the interaction at .5 gives both future sides equal weight in the main slope.
    interaction = (p-.5)*(u-.5)
    base = history + fixed(tests.b, x)
    prior = [u, interaction]+base
    future = [p, interaction]+base
    tests.test('previous_ramp', ramp, x, p, prior, purge=2)
    tests.test('upcoming_ramp', ramp, x, u, future, purge=2)
    tests.test('previous_early', early, x, p, prior, purge=2)
    tests.test('previous_late', late, x, p, prior, purge=2)
    tests.test('unconditional', ramp, x, p, base, purge=2)
    tests.test('latency_adjusted', ramp, x, p, prior+[np.log1p(t.rt)], purge=2)
    tests.test('no_block_adjustment', ramp, x, p, [u, interaction]+history, purge=2)
    if counts.min() >= 20:
        tests.test('supported', ramp, x, p, prior, purge=2)
    for name, mask in [('switches', x & p.ne(u)), ('repeats', x & p.eq(u))]:
        tests.test(name, ramp, mask, u, history+fixed(tests.b, mask), purge=2)
    for group, mask in [('omission', x & t.prior_reward.eq(0)), ('reward', x & t.prior_reward.eq(1))]:
        if cells(p, u, mask).min() >= 8:
            tests.test(group, ramp, mask, p, [u, interaction]+history+fixed(tests.b, mask), purge=2)
    for side in (0, 1):
        mask = x & u.eq(side)
        tests.test(f'to_{side}', ramp, mask, p, history+fixed(tests.b, mask), purge=2)
    for k in range(-4, 0):
        y = s.hz(t.cue, k/4, (k+1)/4)
        tests.test(f'previous_{-k*250}ms', y, x, p, prior, purge=2)
        tests.test(f'upcoming_{-k*250}ms', y, x, u, future, purge=2)
