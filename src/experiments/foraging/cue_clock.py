"""Common-support comparison of the cue boundary to earlier 100 ms boundaries."""
import numpy as np
import pandas as pd

from .contrasts import evaluate
from .observations import contacts
from .transitions import fixed


def run(s, tests):
    t = s.t
    recent = t.responded.shift().rolling(5).mean()
    history = (t.responded & t.rewarded.eq(1)).shift().rolling(5).mean()
    quiet = contacts(s.licks, t.cue-1., t.cue+.1) == 0
    valid = (t.valid & t.prior_response & t.valid.shift().rolling(5).min().eq(1) & quiet
             & s.support(t.cue-1., t.cue+.2) & ((t.cue+.2) <= t.stop_time) & ((t.cue-1.) >= t.start_time))
    base = [t.prior_ipsi, t.prior_reward, recent, history, t.pL, t.pR, np.log1p(t.cue-t.start_time)]
    if s.speed is not None:
        valid &= t.cue_speed.notna()
        base.append(np.log1p(t.cue_speed))
    bins = {k: s.hz(t.cue, k/10, (k+1)/10) for k in range(-10, 2)}
    for label, eligible in [('clock', valid), ('long', valid & (contacts(s.licks, t.cue, t.cue+.2) == 0))]:
        both = [b for b in np.unique(tests.b[eligible])
                if t.responded[eligible & (tests.b == b)].sum() >= 2
                and (~t.responded[eligible & (tests.b == b)]).any()]
        use = eligible & np.isin(tests.b, both)
        design = base+fixed(tests.b, use)
        target = t.responded.to_numpy(float)
        tests.balance.append(dict(session=s.name, test=label, mixed=len(both),
                                  responses=int((use & t.responded).sum()), misses=int((use & ~t.responded).sum())))
        for k in range(-9, 1):
            tests.test(f'{label}_{k}', bins[k]-bins[k-1], use, target, design, purge=5)
        pre = (bins[-2]+bins[-1])/2
        distant = (bins[-6]+bins[-5])/2
        tests.test(label+'_primary', bins[0]-pre, use, target, design, purge=5)
        tests.test(label+'_remote', bins[0]-distant, use, target, design, purge=5)
        tests.test(label+'_dip', pre-distant, use, target, design, purge=5)
        tests.test(label+'_absolute', bins[0], use, target, design, purge=5)
        # Extrapolate the slope from two preceding 200 ms epochs to +50 ms.
        preceding = (bins[-4]+bins[-3])/2
        tests.test(label+'_linear', bins[0]-pre-.75*(pre-preceding), use, target, design, purge=5)
        if label == 'long':
            tests.test('long_later', bins[1]-pre, use, target, design, purge=5)


def finish(tests):
    rows = []
    for group in ['ACB', 'CP', 'ACB_minus_CP']:
        for name in ['clock', 'long']:
            series = [tests.draws.get((f'{name}_{k}', group, 'signed_hz')) for k in range(-9, 1)]
            if not all(series):
                continue
            supports = [{m: len(r) for m, r in item.items()} for item in series]
            assert all(support == supports[0] for support in supports)
            curves = np.stack([np.mean([np.mean(values, axis=0) for values in item.values()], axis=0)
                               for item in series])
            maximum = abs(curves[:, 1:]).max(axis=0)
            for k, v in enumerate(curves):
                rows.append(dict(test=name, group=group, boundary_ms=(k-9)*100, change=v[0],
                                 mice=len(supports[0]), sessions=sum(supports[0].values()),
                                 block_p=evaluate(v, True),
                                 max_p=evaluate(np.r_[abs(v[0]), maximum], False)))
    if rows:
        tests.extra['boundaries'] = [pd.DataFrame(rows)]
