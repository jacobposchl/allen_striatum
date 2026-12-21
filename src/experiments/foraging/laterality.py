"""Within-unit changes in matched asymmetry, testing interactions on common support."""
import numpy as np

from .timing import balance


def run(s, tests):
    t = s.t
    speed = s.speed is not None
    keep = t.isolated & s.support(t.cue-.6, t.offset+.5) & t.cue.sub(.6).ge(t.start_time)
    if speed:
        keep &= t.choice_speed.notna()
    t['matched'] = balance(t, keep, speed)
    available = {}
    for k in range(4):  # 2*ipsilateral + reward
        ok = t.matched.ge(0) & t.condition.eq(k)
        blocks = [len(np.unique(tests.b[ok & t.late.eq(h)])) for h in (0, 1)]
        assert (ok & t.late.eq(1)).sum() == (ok & t.late.eq(0)).sum()
        available[k] = ok.sum() >= 20 and min(blocks) >= 3
        tests.balance.append(dict(session=s.name, ipsi=k//2, reward=k % 2, pairs=ok.sum()//2,
                                  early_blocks=blocks[0], late_blocks=blocks[1], accepted=available[k]))
    change = s.hz(t.choice, 0., .2)-s.hz(t.choice, -.2, 0.)
    last = s.hz(t.offset, 0., .2)-s.hz(t.offset, -.2, 0.)
    earlier = s.hz(t.cue, -.2, 0.)-s.hz(t.cue, -.4, -.2)
    for first, second, name in [(2, 0, 'omitted'), (3, 1, 'rewarded'),
                                (2, 3, 'ipsi_outcome'), (0, 1, 'contra_outcome')]:
        use = t.matched.ge(0) & t.condition.isin([first, second]) & available[first] & available[second]
        a = t.condition.eq(first).astype(float)
        b = t.late
        if first == 2 and second == 0:
            tests.test('ipsi_omit', change, use & a.eq(1), b)
            tests.test('contra_omit', change, use & a.eq(0), b)
        for suffix, y in [('', change), ('_last', last), ('_before', earlier)]:
            tests.test(name+suffix, y, use, a*b, [a, b])
        if name in ('omitted', 'rewarded'):
            left = t.side.eq(0).astype(float)
            tests.test('left_'+name, change, use, left*b, [left, b])
            if use.any():
                # Direct cell means check both coefficient and sign after reorientation.
                diffs = []
                for side in [1, 0]:
                    early, late = [change[use & a.eq(side) & b.eq(k)].mean(0) for k in (0, 1)]
                    diffs.append(late-early)
                np.testing.assert_allclose(tests.units[-1].effect, (diffs[0]-diffs[1])*(1-2*s.ipsi),
                                           atol=1e-9)
