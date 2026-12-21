"""Same-trial cue modulation before observed licking. Include valid no-response trials."""
import numpy as np

from .observations import contacts, measure_speed


def run(s, tests):
    t = s.t
    t['recent_response'] = t.responded.shift().rolling(5).mean()
    t['recent_reward'] = (t.responded & t.rewarded.eq(1)).shift().rolling(5).mean()
    prior_ok = t.valid.shift().rolling(5).min().eq(1)
    keep = (t.valid & prior_ok & t.early_licks.eq(0) & s.support(t.cue-.5, t.cue+.1)
            & t.cue.add(.1).le(t.stop_time) & t.cue.sub(.5).ge(t.start_time))
    if s.speed is not None:
        keep &= t.cue_speed.notna()
    # Only compare locally supported periods. No response-conditioned subsampling of spikes.
    blocks = t.stored_trial_index // 20
    counts = t.loc[keep].groupby(blocks).responded.agg(['sum', 'size'])
    both = counts.index[(counts['sum'] >= 2) & (counts['size']-counts['sum'] >= 1)]
    local = keep & blocks.isin(both)
    tests.balance.append(dict(session=s.name, responded=int((keep & t.responded).sum()),
                              missed=int((keep & ~t.responded).sum()), mixed_blocks=len(both),
                              local_responded=int((local & t.responded).sum()),
                              local_missed=int((local & ~t.responded).sum())))
    history = [t.prior_response, t.prior_ipsi, t.prior_reward, t.recent_response, t.recent_reward,
               t.pL, t.pR, t.elapsed, t.elapsed**2]
    design = history + ([np.log1p(t.cue_speed)] if s.speed is not None else [])
    pre = s.hz(t.cue, -.2, 0)
    event = s.hz(t.cue, 0, .1)
    y = event-pre
    target = t.responded.to_numpy(float)
    tests.test('engagement', y, local, target, design, purge=5)
    indicators = [blocks.eq(b) for b in both[1:]]
    tests.test('within_block', y, local, target, design+indicators, purge=5)
    tests.test('raw', y, local, target)
    tests.test('baseline', pre, local, target, design, purge=5)
    tests.test('cue_rate', event, local, target, design, purge=5)
    tests.test('negative_time', s.hz(t.cue, -.1, 0)-s.hz(t.cue, -.2, -.1),
               local, target, design, purge=5)
    tests.test('no_extra_licks', y, local & (t.responded | t.trial_licks.eq(0)), target, design, purge=5)
    tests.test('broader', y, keep, target, design, purge=5)
    quiet = contacts(s.licks, t.cue-.5, t.cue+.2) == 0
    tests.test('quiet', y, local & quiet & s.support(t.cue-.5, t.cue+.2), target, design, purge=5)
    tests.test('latency', y, keep & t.responded, t.rt.le(.3).astype(float), design+[t.ipsi], purge=5)
