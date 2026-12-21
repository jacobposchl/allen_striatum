"""Compare fast and slower choices to misses on the same local support."""
import numpy as np

from .observations import contacts
from .transitions import fixed


def run(s, tests):
    t = s.t
    delay = t.choice.where(t.responded, t.cue+.3)
    contact_free = contacts(s.licks, t.cue-.5, delay) == 0
    valid = (t.valid & t.prior_response & t.valid.shift().rolling(5).min().eq(1) &
             contact_free & (t.rt.ge(.1) | ~t.responded) &
             s.support(t.cue-.5, delay) & t.start_time.le(t.cue-.5) & t.stop_time.ge(delay))
    base = [t.prior_ipsi, t.prior_reward, t.responded.shift().rolling(5).mean(),
            (t.responded & t.rewarded.eq(1)).shift().rolling(5).mean(), t.pL, t.pR,
            np.log1p(t.cue-t.start_time)]
    if s.speed is not None:
        valid &= t.cue_speed.notna()
        base.append(np.log1p(t.cue_speed))
    pre = s.hz(t.cue, -.2, 0.)
    after = s.hz(t.cue, 0., .1)
    for cutoff, suffix in [(.2, ''), (.3, '_300')]:
        fast = t.responded & t.rt.lt(cutoff)
        slow = t.responded & ~fast
        subset = valid & t.responded
        # A separate response-only fit needs no misses, and can span more recordings.
        tests.test('response_only'+suffix, after-pre, subset, fast, [t.ipsi]+base+fixed(tests.b, subset), purge=5)
        all_three = [i for i in np.unique(tests.b[valid])
                     if all((v & valid & (tests.b == i)).any() for v in (fast, slow, ~t.responded))]
        use = valid & np.isin(tests.b, all_three)
        n = [int((v & use).sum()) for v in (fast, slow, ~t.responded)]
        tests.balance.append(dict(session=s.name, cutoff=cutoff, fast=n[0], slow=n[1],
                                  misses=n[2], blocks=len(all_three)))
        if min(n) < 10 or len(all_three) < 6:
            continue
        adjust = base+fixed(tests.b, use)
        for label, target, other in [('fast', fast, slow), ('slow', slow, fast),
                                     ('fast_minus_slow', fast, ~t.responded)]:
            tests.test(label+suffix, after-pre, use, target, [other]+adjust, purge=5)
            if not suffix:
                tests.test(label+'_pre', pre, use, target, [other]+adjust, purge=5)
                tests.test(label+'_post', after, use, target, [other]+adjust, purge=5)
