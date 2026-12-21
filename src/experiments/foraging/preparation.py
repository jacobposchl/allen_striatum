"""Match faster and slower choices on side within original blocks, with a pre-cue time course."""
import numpy as np
import pandas as pd

from .contrasts import evaluate
from .observations import contacts, measure_speed
from .paired import paired


def run(s, tests):
    t = s.t
    t['foreperiod'] = t.cue-t.start_time
    keep = (t.valid & t.prior_response & t.responded & t.rt.ge(.1) & t.foreperiod.ge(1.) &
            (contacts(s.licks, t.cue-1., t.choice) == 0) & s.support(t.cue-1., t.choice))
    features = [np.log1p(t.foreperiod)*2, t.pL, t.pR, t.prior_ipsi, t.prior_reward, t.stored_trial_index/20]
    if s.speed is not None:
        keep &= t.precue_speed.notna()
        features.append(np.log1p(t.precue_speed))
    x = np.column_stack(features)
    for name, threshold in [('same', .2), ('delayed', .3), ('history', .2)]:
        edges = []
        for i in np.flatnonzero(keep & t.rt.lt(.2)):
            valid = keep & t.rt.ge(threshold) & t.side.eq(t.side.iloc[i]) & (tests.b == tests.b[i])
            if name == 'history':
                valid &= t.prior_reward.eq(t.prior_reward.iloc[i]) & t.prior_ipsi.eq(t.prior_ipsi.iloc[i])
            for j in np.flatnonzero(valid):
                edges.append((np.linalg.norm(x[i]-x[j]), i, j, t.cue.iloc[i], t.cue.iloc[j]))
        ok, event, diff, hz = paired(s, tests, name, edges)
        if ok.any():
            paired_period = t.foreperiod[np.isfinite(event)]
            tests.balance[-1].update(foreperiod_median=paired_period.median(),
                                     foreperiod_p10=paired_period.quantile(.1),
                                     foreperiod_p90=paired_period.quantile(.9),
                                     rt_difference=diff(t.rt.to_numpy())[ok].mean(),
                                     foreperiod_difference=diff(t.foreperiod.to_numpy())[ok].mean(),
                                     prior_reward_difference=diff(t.prior_reward.to_numpy())[ok].mean())
        early, far, near, pre, post = [hz(a, b) for a, b in
                                      [(-1., -.8), (-.6, -.4), (-.4, -.2), (-.2, 0.), (0., .1)]]
        dip = pre-far
        tests.test(name, dip, ok)
        tests.test(name+'_change', post-pre, ok)
        tests.test(name+'_pre', pre, ok)
        tests.test(name+'_post', post, ok)
        if name == 'same':
            tests.test('earlier', far-early, ok)
            tests.test('reference', far, ok)
            tests.test('immediate', pre-near, ok)
            change = [diff(np.log1p(t.foreperiod.to_numpy())), diff(t.prior_reward.to_numpy()),
                      diff(t.prior_ipsi.to_numpy()), diff(t.pL.to_numpy()), diff(t.pR.to_numpy())]
            tests.test('covariates', dip, ok, adjust=change)
            if s.speed is not None:
                speed = np.log1p(measure_speed(s.speed, event-.2, event))
                speed -= np.log1p(measure_speed(s.speed, event-.6, event-.4))
                tests.test('running', dip, ok, adjust=[diff(speed)])
            for k in range(-10, 1):
                tests.test(f'time_{k}', hz(k/10, (k+1)/10), ok)


def finish(tests):
    rows = []
    for group in ['ACB', 'CP', 'ACB_minus_CP']:
        curves = [tests.draws.get((f'time_{k}', group, 'signed_hz')) for k in range(-10, 1)]
        if not all(curves):
            continue
        common = [{m: len(v) for m, v in series.items()} for series in curves]
        assert all(x == common[0] for x in common)
        y = np.stack([np.mean([np.mean(v, axis=0) for v in series.values()], axis=0)
                      for series in curves])
        extremes = abs(y[:, 1:]).max(axis=0)
        for i, line in enumerate(y):
            rows.append(dict(group=group, start_ms=(i-10)*100, hz=line[0],
                             max_p=evaluate(np.r_[abs(line[0]), extremes], False)))
    if rows:
        tests.extra['timecourse'] = [pd.DataFrame(rows)]
