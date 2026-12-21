"""Compare ending versus continuing within a block at a common time after delivery."""
import numpy as np

from .observations import measure_speed
from .paired import paired, self_test


def opportunities(s, blocks):
    t = s.t
    by_group = {}
    rewards = [s.rec.events(x+'_reward')-s.origin for x in ['left', 'right']]
    delivery = np.full(len(t), np.nan)
    for i in np.flatnonzero(t.isolated & t.rewarded.eq(1)):
        row = t.iloc[i]
        actual = rewards[int(row.side)]
        r = actual[np.argmin(abs(actual-row.outcome_time))]
        assert abs(r-row.outcome_time) <= .02
        delivery[i] = r
        events = s.licks[(s.licks >= row.onset) & (s.licks <= row.offset)]
        assert len(events) == row['count']
        ends, middles = by_group.setdefault((blocks[i], row.side), ([], []))
        for k in range(2, len(events)):
            a = events[k]
            ili = a-events[k-1]
            if a-row.onset < .6 or ili > .25 or events[k-1]-events[k-2] > .25:
                continue
            info = (i, a, np.array([a-r, ili, k, k-np.searchsorted(events, a-.45)]))
            if k == len(events)-1:
                ends.append(info)
            elif events[k+1]-a <= .2 and row.offset-a >= .25:
                middles.append(info)
    t['delivery'] = delivery
    edges = []
    for ends, middles in by_group.values():
        for i, a, x in ends:
            for j, b, y in middles:
                if i == j or abs(x[0]-y[0]) > .08:
                    continue
                d = abs(x-y)/[.08, .05, 2, 1]
                if d.max() <= 1:
                    edges.append((np.linalg.norm(d), i, j, a, b))
    return edges


def by_outcome(s, blocks):
    t = s.t
    valid = t.isolated & t.duration.between(.25, 1.4)
    features = np.column_stack([t.duration/.1, t['count'], t.rt/.12])
    edges = []
    for i in np.flatnonzero(valid & t.rewarded.eq(1)):
        group = valid & t.rewarded.eq(0) & t.side.eq(t.side.iloc[i]) & (blocks == blocks[i])
        for j in np.flatnonzero(group):
            d = abs(features[i]-features[j])
            if d.max() <= 1.:
                edges.append((np.linalg.norm(d), i, j, t.offset.iloc[i], t.offset.iloc[j]))
    return edges


def run(s, tests):
    self_test()
    valid, event, diff, hz = paired(s, tests, 'stop', opportunities(s, tests.b))
    pre, post = hz(-.25, -.05), hz(.05, .25)
    effect = post-pre
    tests.test('stop_change', effect, valid)
    tests.test('pre_change', pre-hz(-.45, -.25), valid)
    tests.test('stop_before', pre, valid)
    tests.test('stop_after', post, valid)
    tests.test('stop_later', hz(.25, .45)-pre,
               valid & (diff((s.t.offset.to_numpy()-event >= .45).astype(int)) == -1))
    tests.test('strict_clock', effect, valid & (abs(diff(event-s.t.delivery.to_numpy())) <= .040))
    if s.speed is not None:
        speed = np.log1p(measure_speed(s.speed, event+.05, event+.25))
        speed -= np.log1p(measure_speed(s.speed, event-.25, event-.05))
        tests.test('stop_speed', effect, valid, adjust=[diff(speed)])
    for k in range(-4, 4):
        tests.test(f'stop_bin_{k}', hz(k*.1, (k+1)*.1), valid)
    matched, _, _, rate = paired(s, tests, 'short', by_outcome(s, tests.b))
    tests.test('short_outcome', rate(.05, .25)-rate(-.25, -.05), matched)
    tests.test('short_before', rate(-.25, -.05), matched)
    tests.test('short_after', rate(.05, .25), matched)
