"""Past ipsilateral action contrasts conditional on the upcoming choice."""
import numpy as np
import pandas as pd

from .observations import contacts, measure_speed


def run(s, tests):
    t = s.t
    third = (t.valid & t.responded).shift(2, fill_value=False)
    t['lag2_ipsi'] = t.ipsi.shift(2).where(third, .5)
    t['lag2_reward'] = t.rewarded.shift(2).where(third, 0)
    t['prior_quiet'] = t.cue - t.offset.shift(1)
    target = t.prior_ipsi.to_numpy()
    side = t.ipsi.to_numpy()
    prior = t.prior_response & t.valid & t.responded & t.valid.shift(2, fill_value=False)
    keep = prior & t.since_choice.gt(.5) & s.support(t.cue-.5, t.cue)
    t['ipsi_licks'] = contacts(s.sides[s.ipsi], t.cue-.5, t.cue)
    history = [t.prior_reward, t.pL, t.pR, t.pL.shift(1), t.pR.shift(1),
               np.log1p(t.since_choice), t.elapsed, t.elapsed**2, t.lag2_ipsi, t.lag2_reward, third]
    movement = [np.log1p(t.precue_licks), np.log1p(t.ipsi_licks)]
    if s.speed is not None:
        movement.append(np.log1p(t.precue_speed))
        keep &= t.precue_speed.notna()
    cells = pd.crosstab(t.prior_ipsi[keep], t.ipsi[keep]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    tests.balance.append(dict(session=s.name, cc=cells.iloc[0, 0], ci=cells.iloc[0, 1],
                              ic=cells.iloc[1, 0], ii=cells.iloc[1, 1]))
    if cells.min().min() < 8:
        keep &= False
    y = s.hz(t.cue, -.5, 0.)
    base = history + movement
    tests.test('prior', y, keep, target, [side]+base, purge=2, pair_sides=side)
    # Block fixed effects remove slow drifts in both rates and side bias.
    prior_blocks = pd.get_dummies(t.stored_trial_index // tests.block, dtype=float)
    local = prior_blocks.loc[keep].sum() > 0
    fixed = [prior_blocks[col] for col in prior_blocks.columns[local][1:]]
    tests.test('within_block', y, keep, target, [side]+base+fixed, purge=2)
    # A previous-side effect after a switch can otherwise reflect a distinctive
    # rewarded or unusually long bout, lingering consumption or lateral posture.
    tests.test('bout_adjusted', y, keep & t.prior_quiet.gt(.5), target,
               [side]+base+[np.log1p(t.prior_bout), np.log1p(t.prior_quiet.clip(lower=0)),
                            np.log1p(t.rt), t.ipsi*t.prior_reward], purge=2)
    tests.test('no_upcoming', y, keep, target, base, purge=2)
    tests.test('upcoming', y, keep, side, [target]+base, purge=2)
    tests.test('physical_left', y, keep, target if s.ipsi == 0 else 1.-target, [side]+base, purge=2)
    tests.test('quiet', y, keep & t.precue_licks.eq(0) & t.prior_quiet.gt(1.),
               target, [side]+base+[np.log1p(t.prior_bout)], purge=2, pair_sides=side)
    for start, stop in [(-1.5, -1.), (-1., -.5)]:
        a, b = t.cue + start, t.cue + stop
        more = [np.log1p(contacts(v, a, b)) for v in s.sides]
        if s.speed is not None:
            more.append(np.log1p(measure_speed(s.speed, a, b)))
        tests.test(f'prior_{abs(start):.1f}s', s.hz(t.cue, start, stop),
                   keep & t.since_choice.gt(-start) & s.support(a, b), target, [side]+history+more, purge=2)
    for k in [0, 1]:
        tests.test('upcoming_'+str(k), y, keep & t.ipsi.eq(k), target, base, purge=2)
        tests.test('outcome_'+str(k), y, keep & t.prior_reward.eq(k), target, [side]+base, purge=2)
