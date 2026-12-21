"""Same-block response / nonresponse comparisons using one response per miss."""
import numpy as np

from .observations import contacts, measure_speed
from .paired import paired, self_test


def candidates(t, blocks, initial, strict=False, clean=False):
    features = np.column_stack([t.prior_reward, t.prior_ipsi, t.recent_response*2.5, t.recent_reward*2.5,
                                t.pL, t.pR, np.log1p(t.cue-t.start_time), t.stored_trial_index/10])
    if t.cue_speed.notna().any():
        features = np.column_stack([features, np.log1p(t.cue_speed)])
    edges = []
    for j in np.flatnonzero(initial & ~t.responded & (~t.trial_licks.gt(0) if clean else True)):
        use = initial & t.responded & (blocks == blocks[j]) & t.prior_response.eq(t.prior_response.iloc[j])
        if strict:
            use &= t.pL.eq(t.pL.iloc[j]) & t.pR.eq(t.pR.iloc[j]) & t.prior_reward.eq(t.prior_reward.iloc[j])
        for i in np.flatnonzero(use):
            edges.append((np.linalg.norm(features[i]-features[j]), i, j, t.cue.iloc[i], t.cue.iloc[j]))
    return edges


def run(s, tests):
    self_test()
    t = s.t
    t['recent_response'] = t.responded.shift().rolling(5).mean()
    t['recent_reward'] = (t.responded & t.rewarded.eq(1)).shift().rolling(5).mean()
    valid = (t.valid & t.valid.shift().rolling(5).min().eq(1) &
             (contacts(s.licks, t.cue-.5, t.cue+.2) == 0) &
             s.support(t.cue-.5, t.cue+.2) &
             (t.cue-.5 >= t.start_time) & (t.cue+.2 <= t.stop_time))
    if s.speed is not None:
        valid &= t.cue_speed.notna()
    for name in ['near', 'strict', 'clean']:
        edges = candidates(t, tests.b, valid, strict=name == 'strict', clean=name == 'clean')
        mask, event, diff, hz = paired(s, tests, name, edges)
        pre, after = hz(-.2, 0.), hz(0., .1)
        tests.test(name+'_change', after-pre, mask)
        tests.test(name+'_before', pre, mask)
        tests.test(name+'_after', after, mask)
        tests.test(name+'_negative', pre-hz(-.4, -.2), mask)
        if name == 'near':
            for k in range(-10, 4):
                tests.test(f'cue_bin_{k}', hz(k/20, (k+1)/20), mask)
            tests.test('near_later', hz(.1, .2)-pre, mask)
            if s.speed is not None:
                before = np.log1p(measure_speed(s.speed, event-.2, event))
                next_speed = np.log1p(measure_speed(s.speed, event, event+.1))
                tests.test('near_speed', after-pre, mask, adjust=[diff(next_speed-before)])
        tests.balance[-1].update({k: float(diff(t[k].to_numpy())[mask].mean()) if mask.any() else np.nan
                                  for k in ['recent_response', 'recent_reward', 'prior_reward', 'prior_ipsi',
                                            'pL', 'pR', 'stored_trial_index']})
    # Full coverage comparison using original blocks even when one-to-one support is sparse.
    local = np.zeros(len(t), bool)
    for _, i, j, _, _ in candidates(t, tests.b, valid):
        local[[i, j]] = True
    design = [t.prior_response, t.recent_response, t.recent_reward, t.pL, t.pR, t.prior_reward, t.prior_ipsi]
    if s.speed is not None:
        design += [np.log1p(t.cue_speed)]
    design += [tests.b == i for i in np.unique(tests.b[local])[1:]]
    tests.test('expanded', s.hz(t.cue, 0., .1)-s.hz(t.cue, -.2, 0.), local, t.responded, design, purge=5)
