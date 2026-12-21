"""Is stopping preferentially accompanied by recovery in independently suppressed units?"""
import numpy as np

from .paired import paired
from .stopping import opportunities


def assign(s, original, delta, name, tests, fold):
    groups = list(original)
    s.units[name] = delta
    for region in ['CP', 'ACB']:
        mask = s.units.region.eq(region).to_numpy()
        low, high = mask & (delta < 0.), mask & (delta > 0.)
        enough = min(low.sum(), high.sum()) >= 3
        tests.extra.setdefault('subgroups', []).append(
            s.units.iloc[:1][['region']].assign(region=region, session=s.name, reference=name, fold=fold,
                                               suppressed=int(low.sum()), activated=int(high.sum()),
                                               tied=int((mask & (delta == 0.)).sum()), supported=bool(enough)))
        if enough:
            groups += [(region+'_suppressed', low/low.sum()), (region+'_activated', high/high.sum()),
                       (region+'_difference', low/low.sum()-high/high.sum())]
    tests.groups = groups


def run(s, tests):
    t = s.t
    valid, _, _, hz = paired(s, tests, 'stop', opportunities(s, tests.b))
    pre, post = hz(-.25, -.05), hz(.05, .25)
    long = t.isolated & t.duration.ge(1.1) & t.rewarded.eq(1) & t.precue_licks.eq(0)
    mid = s.hz(t.onset, .5, .9)
    delta = mid-s.hz(t.cue, -.45, -.05)
    relative = mid-s.hz(t.onset, -.25, -.05)
    base = tests.groups
    for k in range(3):
        train = long & (tests.b % 3 == k)
        other = tests.b % 3 != k
        mask = valid & other
        key = '' if k == 0 else f'_fold{k}'
        tests.balance[-1][f'train{k}'] = int(train.sum())
        tests.balance[-1][f'evaluation{k}'] = int(mask.sum())
        if train.sum() < 20 or len(np.unique(tests.b[train])) < 6:
            continue
        assert not set(tests.b[train]).intersection(tests.b[mask])
        t['train'+key] = train
        assign(s, base, delta[train].mean(axis=0), 'training_delta'+key, tests, k)
        tests.test('validation'+key, delta, long & other)
        tests.test('rebound'+key, post-pre, mask)
        if k:
            continue
        tests.test('before', pre, mask)
        tests.test('after', post, mask)
        tests.test('earlier_change', pre-hz(-.45, -.25), mask)
        tests.test('later_change', hz(.25, .45)-pre, mask)
        assign(s, base, relative[train].mean(axis=0), 'onset_delta', tests, k)
        tests.test('alternate', post-pre, mask)
        tests.test('alternate_validation', relative, long & other)
    tests.groups = base
