"""Out-of-block lag comparison invariant to offset and positive gain of the mean curves."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .timing import balance

LAGS = np.array([0, -1, 1, -2, 2])


def match_blocks(t, valid, b, speed):
    """Pair whole blocks on common side x outcome support. Never split a clock-crossing block."""
    eras = t.groupby(b).late.agg(['min', 'max'])
    counts = pd.crosstab(b[valid], t.condition[valid]).reindex(
        index=eras.index, columns=range(4), fill_value=0)
    a, z = counts.loc[eras['max'] == 0], counts.loc[eras['min'] == 1]
    overlap = np.minimum(a.to_numpy()[:, None, :], z.to_numpy()[None, :, :]).sum(axis=-1)
    rows, cols = linear_sum_assignment(-overlap)
    matches = []
    for i, j in zip(rows, cols):
        left, right = a.index[i], z.index[j]
        ids = balance(t, valid & np.isin(b, [left, right]), speed)
        if not (ids >= 0).any():
            continue
        e, l = [np.flatnonzero((ids >= 0) & t.late.eq(k)) for k in [0, 1]]
        e, l = [v[np.argsort(ids[v])] for v in (e, l)]
        assert len(e) == len(l) and (ids[e] == ids[l]).all()
        assert (t.condition.to_numpy()[e] == t.condition.to_numpy()[l]).all()
        matches.append((e, l))
    matches.sort(key=lambda m: -len(m[0]))
    # Assign by pair count using behavior alone.
    folds = [[], []]
    for m in matches:
        sizes = [sum(len(e) for e, _ in fold) for fold in folds]
        folds[np.argmin(sizes)].append(m)
    return folds


def profile(a):
    c = a - a.mean(axis=-1, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-9)


def correlations(early, late):
    """Positive lag means a later late-session profile. No circular wrapping."""
    e, l = profile(early), profile(late)
    return np.stack([np.sum(e[..., max(0, -k):e.shape[-1]-max(0, k)] *
                            l[..., max(0, k):l.shape[-1]-max(0, -k)], axis=-1)
                     for k in LAGS], axis=-1)


def select(corr):
    # Zero lag preferred in case of ties. Tied non-zero opposite shifts give zero.
    best = np.argmax(corr, axis=-1)
    ties = (corr >= corr.max(axis=-1, keepdims=True)-1e-10).sum(axis=-1)
    return np.where(ties == 1, best, 0)


def self_test():
    x = np.zeros((2, 10))
    x[:, 3] = 10.
    np.testing.assert_array_equal(select(correlations(x, x*2+3)), [0, 0])
    y = np.roll(x, 1, axis=1)
    np.testing.assert_array_equal(LAGS[select(correlations(x, y))], [1, 1])
    np.testing.assert_array_equal(LAGS[select(correlations(y, x))], [-1, -1])
    assert (select(correlations(x*0, x)) == 0).all()


def fold_curves(windows, fold, signs):
    total = sum(len(e) for e, _ in fold)
    plus = sum(windows[e].sum(axis=0) + windows[l].sum(axis=0) for e, l in fold)
    change = np.stack([windows[l].sum(axis=0) - windows[e].sum(axis=0) for e, l in fold])
    return plus/(2*total), change/(2*total), signs


def evaluate_folds(data):
    folds, output = [], {}
    for center, delta, signs in data:
        d = (signs @ delta.reshape(len(delta), -1)).reshape(-1, *center.shape)
        early, late = center-d, center+d
        a = early[..., 5:9].mean(axis=-1) - early[..., 1:5].mean(axis=-1)
        b = late[..., 5:9].mean(axis=-1) - late[..., 1:5].mean(axis=-1)
        r = correlations(early, late)
        folds.append((a, b, r, select(r)))
    (a, b, r, i), (c, d, q, j) = folds
    # Test the exact lag chosen by the other fold, including zero (no selection).
    def gain(matrix, index):
        return np.take_along_axis(matrix, index[..., None], axis=-1)[..., 0] - matrix[..., 0]
    output['lag_gain'] = (gain(q, i)+gain(r, j))*.5
    output['aligned_hz'] = (np.sign(b-a)*(d-c) + np.sign(d-c)*(b-a))*.5
    output['lag_product_ms2'] = (LAGS[i]*LAGS[j])*2500.
    # Both halves of each split must agree and clear one Hz in opposite directions.
    output['reversal_fraction'] = (((a < -1) & (c < -1) & (b > 1) & (d > 1)) |
                                   ((a > 1) & (c > 1) & (b < -1) & (d < -1))).astype(float)
    return output, dict(early_a=a[0], late_a=b[0], early_b=c[0], late_b=d[0],
                        lag_a=50*LAGS[i[0]], lag_b=50*LAGS[j[0]])


def run(s, tests):
    self_test()
    t = s.t
    ok = t.isolated & s.support(t.cue-.75, t.offset+.5) & (t.cue-.75 >= t.start_time)
    folds = match_blocks(t, ok, tests.b, s.speed is not None)
    t['block_pair'] = -1
    t['lag_fold'] = -1
    n = [sum(len(e) for e, _ in f) for f in folds]
    accepted = min(map(len, folds)) >= 3 and min(n) >= 20
    tests.balance.append(dict(session=s.name, pairs_a=n[0], pairs_b=n[1],
                              blocks_a=len(folds[0]), blocks_b=len(folds[1]), accepted=accepted))
    if not accepted:
        return
    signs = []
    for k, fold in enumerate(folds):
        signs.append(tests.sign[:, [tests.b[e[0]] for e, _ in fold]])
        for e, l in fold:
            ix = np.r_[e, l]
            t.loc[t.index[ix], 'block_pair'] = tests.b[e[0]]
            t.loc[t.index[ix], 'lag_fold'] = k
    assert t.groupby(tests.b).lag_fold.max().isin([-1, 0, 1]).all()
    assert not set(tests.b[t.lag_fold == 0]).intersection(tests.b[t.lag_fold == 1])
    keep = t.lag_fold.ge(0)
    contrast = s.hz(t.choice, 0., .2)-s.hz(t.choice, -.2, 0.)
    tests.test('matched_asymmetry', contrast, keep, t.late)
    for name, event in [('first_lag', t.choice), ('cue_lag', t.cue), ('control_lag', t.cue-.5)]:
        windows = np.stack([s.hz(event, i/20, (i+1)/20) for i in range(-5, 5)], axis=-1)
        assert np.isfinite(windows[keep]).all()
        data = [fold_curves(windows, f, w) for f, w in zip(folds, signs)]
        scores = {}
        for i in range(0, tests.repeats+1, 100):
            output, details = evaluate_folds([(x, d, w[i:i+100]) for x, d, w in data])
            if i == 0:
                tests.extra.setdefault('lags', []).append(s.units[['global_unit_id', 'id']].assign(
                    test=name, session=s.name, **details, **{k: v[0] for k, v in output.items()}))
            for key, val in output.items():
                scores.setdefault(key, []).append(val)
        stats = {k: np.concatenate(v) for k, v in scores.items()}
        for group, weights in tests.groups:
            row = dict(test=name, mouse=s.mouse, session=s.name, group=group,
                       units=int(np.count_nonzero(weights)), trials=2*sum(n), blocks=2*sum(map(len, folds)))
            for metric, values in stats.items():
                draws = values @ weights
                row[metric] = draws[0]
                tests.draws.setdefault((name, group, metric), {}).setdefault(s.mouse, []).append(draws)
            tests.recordings.append(row)
