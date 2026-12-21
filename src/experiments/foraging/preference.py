"""Do side preferences at the choice recur before the cue on different trials?"""
import numpy as np

from .contrasts import score
from .observations import contacts, measure_speed
from .transitions import cells, fixed


def run(s, tests, pair_check=None):
    t = s.t
    block = tests.b
    local = t.stored_trial_index % tests.block
    inside = local.between(2, tests.block-2)
    p, u = t.prior_ipsi, t.ipsi
    y = s.hz(t.choice, -.1, .1)
    prev = (t.valid & t.responded).shift(2, fill_value=False)
    lick = t.isolated & t.prior_response & inside
    nuisance = [p, t.prior_reward, t.rewarded, np.log1p(t.rt), t.elapsed, t.pL, t.pR]
    earlier = s.hz(t.cue, -1., -.5)
    later = s.hz(t.cue, -.5, 0.)
    time = t.cue-t.offset.shift(1)
    quiet = (t.valid & t.responded & t.prior_response & t.valid.shift(2, fill_value=False) & inside &
             time.gt(1.) & (contacts(s.licks, t.cue-1., t.cue) == 0) & s.support(t.cue-1., t.cue))
    adjust = [p, (p-.5)*(u-.5), t.prior_reward, t.pL, t.pR, t.elapsed, np.log1p(t.prior_bout),
              np.log1p(time.clip(lower=0)), prev, u.shift(2).where(prev, .5),
              t.rewarded.shift(2).where(prev, 0)]
    if s.speed is not None:
        lick &= t.choice_speed.notna()
        nuisance.append(np.log1p(t.choice_speed))
        speed = measure_speed(s.speed, t.cue-1., t.cue-.5)
        quiet &= t.precue_speed.notna() & np.isfinite(speed)
        adjust += [np.log1p(t.precue_speed), np.log1p(speed)]
    for k in range(3):
        train, test = block % 3 == k, block % 3 != k
        fit = train & lick
        x = test & quiet
        counts = cells(p, u, x)
        key = '' if k == 0 else f'_fold{k}'
        weights = score(y[fit], u.to_numpy()[fit], np.column_stack(nuisance)[fit])
        entry = dict(session=s.name, fold=k, train=int(fit.sum()), train_ipsi=int(u[fit].sum()),
                     cc=counts[0], ci=counts[1], ic=counts[2], ii=counts[3], fit=False)
        tests.balance.append(entry)
        if (weights is None or len(np.unique(block[fit])) < 6 or
                min(int(u[fit].sum()), int((1-u[fit]).sum())) < 10):
            continue
        assert not set(block[fit]).intersection(block[x])
        entry['fit'] = True
        direction = np.sign(weights.sum(axis=0))
        s.units['preference'+key] = weights.sum(axis=0)
        t['trained'+key] = fit
        tests.test('lick_preference'+key, y*direction, test & lick, u, nuisance)
        if pair_check is not None:
            if counts.min() >= 8:
                pair_check(s, tests, x, direction, key)
            continue
        if counts.min() < 8:
            continue
        controls = adjust + fixed(block, x)
        tests.test('coming'+key, later*direction, x, u, controls)
        tests.test('past'+key, later*direction, x, p, [u]+controls[1:])
        tests.test('coming_change'+key, (later-earlier)*direction, x, u, controls)
        tests.test('coming_early'+key, earlier*direction, x, u, controls)
        if k:
            continue
        tests.test('past_change', (later-earlier)*direction, x, p, [u]+controls[1:])
        tests.test('coming_rt', later*direction, x, u, controls+[np.log1p(t.rt)])
        future = x & (t.responded & t.valid).shift(-1, fill_value=False)
        tests.test('one_ahead', later*direction, future, t.ipsi.shift(-1),
                   [u]+adjust+fixed(block, future))
        for name, mask in [('change_side', x & p.ne(u)), ('stay_side', x & p.eq(u))]:
            tests.test(name, later*direction, mask, u, adjust[2:]+fixed(block, mask))
        for i in range(-4, 0):
            tests.test(f'bin_{i}', s.hz(t.cue, i/4, (i+1)/4)*direction, x, u, controls)
