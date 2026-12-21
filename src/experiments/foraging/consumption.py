"""Compare recovery across the final contact and an interior contact of the same bout."""
import numpy as np
import pandas as pd

from .observations import measure_speed


def interior(licks, onset, offset):
    times = licks[(licks >= onset) & (licks <= offset)]
    # No overlap of middle ±250 ms with either boundary ±250 ms.
    if len(times) < 5:
        return np.nan
    eligible = ((times[1:-1]-onset >= .5) & (offset-times[1:-1] >= .5)
                & (times[1:-1]-times[:-2] <= .25) & (times[2:]-times[1:-1] <= .25))
    options = times[1:-1][eligible]
    return options[np.argmin(abs(options-(onset+offset)/2))] if len(options) else np.nan


def run(s, tests):
    t = s.t
    t['mid'] = [interior(s.licks, a, b) if valid else np.nan
                for a, b, valid in zip(t.onset, t.offset, t.isolated)]
    before = s.hz(t.offset, -.25, -.05)
    after = s.hz(t.offset, .05, .25)
    mid_pre = s.hz(t.mid, -.25, -.05)
    mid_post = s.hz(t.mid, .05, .25)
    baseline = s.hz(t.onset, -.25, -.05)
    y = after - before - (mid_post - mid_pre)
    keep = t.isolated & t.mid.notna()
    reward = keep & t.rewarded.eq(1)
    tests.test('recovery', y, reward)
    tests.test('offset', after-before, reward)
    tests.test('interior', mid_post-mid_pre, reward)
    tests.test('suppression', before-baseline, reward)
    tests.test('mid_suppression', (mid_pre+mid_post)/2-baseline, reward)
    tests.test('precue_reference', before-s.hz(t.cue, -.25, -.05), reward)
    tests.test('omission', y, keep & t.rewarded.eq(0))
    tests.test('shorter', y, reward & t.duration.lt(1.6))
    tests.test('longer', y, reward & t.duration.ge(1.6))
    t['duration_bin'] = np.floor(t.duration/.3)
    both = t.loc[keep].groupby(['ipsi', 'duration_bin']).rewarded.transform('nunique')
    overlap = t.index.isin(both.index[both == 2])
    tests.test('reward_difference', y, overlap, t.rewarded,
               [t.ipsi, t.duration, np.log1p(t['count']), np.log1p(t.rt), t.pL, t.pR, t.elapsed])
    if s.speed is not None:
        def delta(event):
            return (np.log1p(measure_speed(s.speed, event+.05, event+.25))
                    - np.log1p(measure_speed(s.speed, event-.25, event-.05)))
        t['movement_difference'] = delta(t.offset) - delta(t.mid)
        tests.test('speed_adjusted', y, reward, adjust=[t.movement_difference])
    diag = t.loc[t.isolated].groupby('rewarded').agg(bouts=('side', 'size'), interior=('mid', 'count'),
                                                     median_length=('duration', 'median')).reset_index()
    tests.balance.append(diag.assign(session=s.name))
