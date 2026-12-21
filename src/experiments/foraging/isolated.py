"""Are response effects present for isolated misses within an otherwise active period?"""
import numpy as np

from .observations import contacts
from .transitions import fixed


def run(s, tests):
    t = s.t
    t['recent_response'] = t.responded.shift().rolling(5).mean()
    t['recent_reward'] = (t.responded & t.rewarded.eq(1)).shift().rolling(5).mean()
    valid = (t.valid & t.valid.shift().rolling(5).min().eq(1) & t.early_licks.eq(0)
             & s.support(t.cue-.5, t.cue+.2) & ((t.cue+.2) <= t.stop_time) & ((t.cue-.5) >= t.start_time))
    baseline, after = s.hz(t.cue, -.2, 0.), s.hz(t.cue, 0., .1)
    outcome = after-baseline
    history = [t.prior_ipsi, t.prior_reward, t.recent_response, t.recent_reward, t.pL, t.pR,
               np.log1p(t.cue-t.start_time)]
    if s.speed is not None:
        valid &= t.cue_speed.notna()
        history += [np.log1p(t.cue_speed)]
    prior = valid & t.prior_response
    isolated = prior & (t.valid & t.responded).shift(-1, fill_value=False)
    boundary = (t.stored_trial_index % tests.block).between(5, tests.block-2)
    silent = (contacts(s.licks, t.cue-.5, t.cue+.2) == 0)
    # Original trials are retained, even when only a minority of blocks are usable.
    for name, mask in [('isolated', isolated), ('silent', isolated & silent),
                       ('prior_only', prior), ('interior', isolated & boundary),
                       ('clean', isolated & (t.responded | t.trial_licks.eq(0)))]:
        mixed = [b for b in np.unique(tests.b[mask])
                 if t.responded[mask & (tests.b == b)].sum() >= 2
                 and (~t.responded[mask & (tests.b == b)]).any()]
        keep = mask & np.isin(tests.b, mixed)
        trials = t.responded.to_numpy(float)
        tests.balance.append(dict(session=s.name, subset=name, blocks=len(mixed),
                                  responses=int((keep & t.responded).sum()), misses=int((keep & ~t.responded).sum()),
                                  all_misses=int((mask & ~t.responded).sum())))
        design = history + fixed(tests.b, keep)
        tests.test(name, outcome, keep, trials, design, purge=5)
        if name == 'isolated':
            tests.test('before', baseline, keep, trials, design, purge=5)
            tests.test('after', after, keep, trials, design, purge=5)
            tests.test('before_change', baseline-s.hz(t.cue, -.4, -.2), keep, trials, design, purge=5)
            tests.test('early', s.hz(t.cue, 0., .05)-baseline, keep, trials, design, purge=5)
            tests.test('second', s.hz(t.cue, .05, .1)-baseline, keep, trials, design, purge=5)
