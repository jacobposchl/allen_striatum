"""Cross-block prediction of cue-window contrasts from slower-choice firing."""
import numpy as np

from . import regional

EDGES = np.arange(-8, 1) / 40.


def overlap(rt, lo, hi):
    left = np.maximum(lo, rt[:, None] + EDGES[:-1])
    right = np.minimum(hi, rt[:, None] + EDGES[1:])
    return np.maximum(0., right-left) / (hi-lo)


def template(s, delay):
    anchor = s.t.choice - delay
    ref = s.hz(anchor, -.3, -.2)
    return np.stack([s.hz(anchor, a, b)-ref for a, b in zip(EDGES[:-1], EDGES[1:])], axis=1)


def save(s, tests, name, contribution, selected):
    # Includes donor activity in its own original block, not in the prediction's block.
    values = tests.sign @ (contribution/selected.sum())
    stats = dict(test=name, mouse=s.mouse, session=s.name, trials=int(selected.sum()),
                 blocks=len(np.unique(tests.b[selected])), covariates=0)
    tests.audit.append(dict(**stats, status='signed'))
    tests.units.append(s.units[['global_unit_id']].assign(test=name, effect=values[0], scale='Hz'))
    for group, weights in tests.groups:
        v = values @ weights
        tests.recordings.append(dict(**stats, group=group, units=np.count_nonzero(weights),
                                     signed_hz=v[0]))
        tests.draws.setdefault((name, group, 'signed_hz'), {}).setdefault(s.mouse, []).append(v)


def run(s, tests):
    np.testing.assert_allclose(overlap(np.array([.1, .15, .2, .25, .3]), 0., .1).sum(1),
                               [1., 1., 1., .5, 0.], atol=1e-10)
    np.testing.assert_allclose(overlap(np.array([.1, .15, .2]), -.2, 0.).sum(1),
                               [.5, .25, 0.], atol=1e-10)
    t, blocks = s.t, tests.b
    if any(g == 'ACB_minus_CP' for g, _ in tests.groups):
        tests.groups.extend([(g+'_paired', w) for g, w in tests.groups if g in ('ACB', 'CP')])
    keep, x = regional.eligible(s)
    ok, _, diff, hz = regional.match(s, tests, keep, x, 'base', .1, .2)
    tests.test('base', hz(0., .1)-hz(-.2, 0.), ok)
    lag = t.rt.to_numpy()
    pre, post = [diff(overlap(lag, a, b)) for a, b in [(-.2, 0.), (0., .1)]]
    actual_pre, actual_post = hz(-.2, 0.), hz(0., .1)
    real, sham = template(s, 0.), template(s, .5)
    for threshold, prefix in [(.2, ''), (.3, 'delay300_'), (.4, 'delay400_')]:
        selected = np.zeros_like(ok)
        counts = np.zeros(len(t), int)
        shape = (tests.sign.shape[1], len(s.units))
        rows = {key: np.zeros(shape) for key in ('obs_pre', 'obs_post', 'pred_pre', 'pred_post',
                                                 'sham', 'reversed_shape')}
        direct = np.zeros(len(s.units))
        for block in np.unique(blocks[ok]):
            for side in [0, 1]:
                same = t.side.eq(side).to_numpy()
                target = ok & same & (blocks == block)
                if not target.any():
                    continue
                donors = np.asarray(keep) & same & (blocks != block) & (lag >= threshold)
                counts[target] = donors.sum()
                if donors.sum() < 12 or len(np.unique(blocks[donors])) < 4:
                    continue
                assert not set(blocks[target]) & set(blocks[donors])
                selected |= target
                rows['obs_pre'][block] += actual_pre[target].sum(0)
                rows['obs_post'][block] += actual_post[target].sum(0)
                a, b = pre[target].sum(0), post[target].sum(0)
                direct += ((post[target]-pre[target]) @ real[donors].mean(0)).sum(0)
                for key, w, source in [('pred_pre', a, real), ('pred_post', b, real),
                                       ('sham', b-a, sham), ('reversed_shape', (b-a)[::-1], real)]:
                    contribution = np.einsum('i,tij->tj', w, source[donors])/donors.sum()
                    np.add.at(rows[key], blocks[donors], contribution)
        t[prefix+'donors'] = counts
        t['used_'+prefix+'observed'] = selected
        n_blocks = len(np.unique(blocks[selected]))
        tests.balance.append(dict(session=s.name, comparison=prefix+'transfer', pairs=selected.sum(),
                                  blocks=n_blocks, donors=(keep & (lag >= threshold)).sum()))
        if selected.sum() < 20 or n_blocks < 6:
            tests.audit.append(dict(test=prefix+'observed', status='insufficient', session=s.name,
                                    mouse=s.mouse, blocks=n_blocks, trials=int(selected.sum())))
            continue
        rows['observed'] = rows['obs_post']-rows['obs_pre']
        rows['predicted'] = rows['pred_post']-rows['pred_pre']
        rows['residual'] = rows['observed']-rows['predicted']
        np.testing.assert_allclose(rows['predicted'].sum(0), direct, atol=1e-9)
        np.testing.assert_allclose(rows['observed'].sum(0),
                                   (actual_post-actual_pre)[selected].sum(0), atol=1e-9)
        for key, arr in rows.items():
            assert np.isfinite(arr).all()
            save(s, tests, prefix+key, arr, selected)
