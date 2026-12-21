"""Does cue or first contact better align the fast-minus-slower regional trajectory?"""
import numpy as np
import pandas as pd

from . import regional

METRIC = 'signed_error_hz2'
WINDOWS = np.arange(-8, 4)*5  # 5 ms steps relative to cue
GRID = np.arange(-120, 0)


def aligned(template, latency):
    bins = np.rint(latency/.005).astype(int)
    starts = WINDOWS[None, :]-bins[:, None]-GRID[0]
    assert starts.min() >= 0 and starts.max()+5 <= len(GRID)
    # Mean rates in five consecutive 5-ms intervals (not point samples).
    integral = np.r_[0., np.cumsum(template)]
    return (integral[starts+5]-integral[starts])/5.


def losses(actual, cue, lick):
    assert actual.shape == cue.shape == lick.shape
    result = dict(uncentered=((actual-cue)**2-(actual-lick)**2).mean(1))
    y, c, l = [x-x.mean(1, keepdims=True) for x in (actual, cue, lick)]
    error = (y-c)**2-(y-l)**2
    result.update(clock=error.mean(1), pre_clock=error[:, :8].mean(1),
                  post_clock=error[:, 8:].mean(1), cue_gain=(y*y-(y-c)**2).mean(1),
                  lick_gain=(y*y-(y-l)**2).mean(1), agreement=(2*y*(l-c)).mean(1),
                  size_penalty=(c*c-l*l).mean(1))
    np.testing.assert_allclose(result['clock'], result['lick_gain']-result['cue_gain'], atol=1e-9)
    np.testing.assert_allclose(result['clock'], result['agreement']+result['size_penalty'], atol=1e-9)
    return result


def self_test():
    synthetic = (GRID == -25).astype(float)*10
    lick = aligned(synthetic, np.array([.1, .15, .2, .25]))
    np.testing.assert_array_equal(lick.argmax(1), [7, 9, 11, 0])
    cue = np.tile(lick[0], (4, 1))
    assert losses(cue, cue, lick)['clock'].mean() < 0
    assert losses(lick, cue, lick)['clock'].mean() > 0


def record(tests, s, blocks, selected, group, weights, prefix, scores):
    info = dict(mouse=s.mouse, session=s.name, group=group, units=int(np.count_nonzero(weights)),
                trials=selected.sum(), blocks=len(np.unique(blocks)), covariates=0)
    for name, values in scores.items():
        key = prefix+name
        assert len(values) == selected.sum() and np.isfinite(values).all()
        contribution = np.bincount(blocks, weights=values, minlength=tests.sign.shape[1])/len(values)
        draws = tests.sign @ contribution
        np.testing.assert_allclose(draws[0], values.mean(), atol=1e-10)
        tests.recordings.append(dict(test=key, **info, **{METRIC: draws[0]}))
        tests.draws.setdefault((key, group, METRIC), {}).setdefault(s.mouse, []).append(draws)


def run(s, tests):
    self_test()
    keep, x = regional.eligible(s)
    t = s.t
    keep &= t.rt.lt(.4) & t.stored_trial_index.mod(tests.block).ne(0)
    pairs, _, _, hz = regional.match(s, tests, keep, x, 'base', .1, .2)
    tests.test('base', hz(0., .1)-hz(-.2, 0.), pairs)
    weights = {g: w for g, w in tests.groups if g in ('ACB', 'CP', 'ACB_minus_CP')}
    if 'ACB_minus_CP' not in weights:
        return
    i = np.flatnonzero(pairs)
    j = pd.Index(t.stored_trial_index).get_indexer(t.base_other_trial.iloc[i])
    assert (j >= 0).all() and np.all(tests.b[i] == tests.b[j])
    rt = t.rt.to_numpy()
    side = t.side.to_numpy()
    np.testing.assert_array_equal(side[i], side[j])
    matrix = np.column_stack(list(weights.values()))
    cue = np.stack([s.hz(t.cue, k*.005, (k+5)*.005) @ matrix for k in WINDOWS], axis=1)
    lick = np.stack([s.hz(t.choice, k*.005, (k+1)*.005) @ matrix for k in GRID], axis=1)
    assert np.isfinite(cue[keep]).all() and np.isfinite(lick[keep]).all()
    for fold, prefix in [(1, ''), (0, 'swap_')]:
        fit = np.asarray(keep) & (tests.b % 2 != fold)
        use = (tests.b[i] % 2 == fold)
        assert not set(tests.b[fit]) & set(tests.b[i[use]])
        counts = []
        for k in (0, 1):
            for fast in [True, False]:
                train = fit & (side == k) & ((rt < .2) == fast)
                count = int(train.sum())
                nblocks = len(np.unique(tests.b[train]))
                if count < 10 or nblocks < 4:
                    use &= side[i] != k
                counts.append(dict(session=s.name, train_parity=1-fold, side=k, fast=fast,
                                   examples=count, blocks=nblocks))
        tests.extra.setdefault('donors', []).append(pd.DataFrame(counts))
        a, b = i[use], j[use]
        selected = np.zeros(len(t), bool)
        selected[a] = True
        t['used_'+prefix+'clock'] = selected
        nb = len(np.unique(tests.b[a]))
        valid = len(a) >= 20 and nb >= 6
        tests.audit.append(dict(test=prefix+'clock', mouse=s.mouse, session=s.name, trials=len(a),
                                blocks=nb, covariates=0, status='signed' if valid else 'insufficient'))
        if not valid:
            continue
        for col, (group, w) in enumerate(weights.items()):
            observed = cue[a, :, col]-cue[b, :, col]
            cue_pred = np.zeros_like(observed)
            lick_pred = np.zeros_like(observed)
            for k in (0, 1):
                idx = side[a] == k
                if not idx.any():
                    continue
                for fast, rows, sign in [(True, a, 1.), (False, b, -1.)]:
                    train = fit & (side == k) & ((rt < .2) == fast)
                    cue_pred[idx] += sign*cue[train, :, col].mean(0)
                    lick_pred[idx] += sign*aligned(lick[train, :, col].mean(0), rt[rows[idx]])
            scores = losses(observed, cue_pred, lick_pred)
            record(tests, s, tests.b[a], selected, group, w, prefix, scores)
            tests.extra.setdefault('scores', []).append(pd.DataFrame(dict(
                session=s.name, mouse=s.mouse, group=group, test_parity=fold,
                fast_id=t.stored_trial_index.to_numpy()[a], slow_id=t.stored_trial_index.to_numpy()[b],
                block=tests.b[a], **scores)))
            tests.extra.setdefault('curves', []).append(pd.DataFrame(dict(
                session=s.name, mouse=s.mouse, group=group, test_parity=fold,
                start_ms=5*WINDOWS, observed=observed.mean(0),
                cue=cue_pred.mean(0), contact=lick_pred.mean(0))))
