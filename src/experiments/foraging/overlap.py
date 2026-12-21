"""Disjoint pairs to probe whether pre-cue transfer depends on side-specific response latency."""
import numpy as np

from . import preference
from .paired import paired


def match(s, tests, x, direction, key):
    t = s.t
    for name in ['local', 'latency', 'reward']:
        if key and name != 'latency':
            continue
        edges = []
        for i in np.flatnonzero(x & t.ipsi.eq(1)):
            valid = x & t.ipsi.eq(0) & t.prior_ipsi.eq(t.prior_ipsi.iloc[i]) & (tests.b == tests.b[i])
            if name == 'reward':
                valid &= t.prior_reward.eq(t.prior_reward.iloc[i])
            for j in np.flatnonzero(valid):
                delay = abs(t.rt.iloc[i]-t.rt.iloc[j])
                cost = abs(i-j)/20 + abs(t.prior_reward.iloc[i]-t.prior_reward.iloc[j])
                if name != 'local':
                    if delay > .075:
                        continue
                    cost += delay/.075
                edges.append((cost, i, j, t.cue.iloc[i], t.cue.iloc[j]))
        use, _, diff, hz = paired(s, tests, name+key, edges)
        if use.any():
            lag = diff(t.rt.to_numpy())[use]
            tests.balance[-1].update(mean_ms=lag.mean()*1000, mean_abs_ms=abs(lag).mean()*1000,
                                     prior_reward=diff(t.prior_reward.to_numpy())[use].mean())
            if name != 'local':
                assert abs(lag).max() <= .075
        tests.test(name+key, hz(-.5, 0.)*direction, use)
        if name == 'latency' and not key:
            tests.test('previous_window', hz(-1., -.5)*direction, use)
            tests.test('ramp', (hz(-.5, 0.)-hz(-1., -.5))*direction, use)
            tests.test('positive', diff(s.hz(t.choice, -.1, .1))*direction, use)
            tests.test('paired_raw', hz(-.5, 0.), use)


def run(s, tests):
    preference.run(s, tests, pair_check=match)
