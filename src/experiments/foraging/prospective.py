"""Chronological incremental forecasts of a registered response in [0,200) ms."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from src.data.io import ACTIVE_H5_ROOT
from src.data.recording import Recording
from .behavior import save
from .contrasts import mouse_p
from .eligibility import get_inputs, read
from .observations import contacts
from .trial_clock import eligible, labels, roster

BASE = ['minutes', 'log_wait', 'log_delay', 'log_interval', 'contacts',
        'prev_right', 'prev_miss', 'prev_win', 'prev_fast', 'prev_rt',
        'prev_left_p', 'prev_right_p', 'fast5', 'miss5', 'win5']
REGIONAL = ['primary', 'guarded', 'detrended', 'lag']
FLAGS = ['fast', 'early', 'usual_fast', 'slow', 'miss', 'bad', 'pre_contact', 'early_contact']


def neural(rec, units, cue):
    # Native source seconds. Always left closed and right open.
    edges = cue[:, None] + np.array([-.200, -.100, -.050, -.025, 0.])
    diff = np.zeros((len(cue), 2))
    for region, sign in [('CP', 1), ('ACB', -1)]:
        rows = units.loc[units.region.eq(region), 'source_unit_row']
        counts = np.zeros((len(cue), 4), dtype=int)
        for row in rows:
            spikes = rec.spikes(int(row))
            counts += np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
        diff += sign * (counts[:, [3, 2]]/.025 - counts[:, [0]]/.100) / len(rows)
    f = pd.DataFrame(diff, columns=['primary', 'guarded'])
    f['lag'] = f.primary.shift()
    f['detrended'] = f.primary - f.lag.rolling(20, min_periods=1).mean()
    return f


def behavior(t, cue, licks, y):
    # Source history is shifted on the original unfiltered rows, within recording.
    start, delay = t.start_time.to_numpy(float), t.delay_start_time.to_numpy(float)
    assert (np.diff(cue) > 0).all() and (t.stop_time.to_numpy()[:-1] <= start[1:]).all()
    win = t.rewarded_historyL.eq(1) | t.rewarded_historyR.eq(1)
    assert not (win & y.miss).any()
    assert t[['rewarded_historyL', 'rewarded_historyR']].isin([0, 1]).all().all()
    response_end = t.reward_outcome_time + t.reward_delay
    for times, which in [(t.reward_outcome_time, y.response), (response_end, win)]:
        assert (times.to_numpy()[:-1][which.to_numpy()[:-1]] < cue[1:][which.to_numpy()[:-1]]).all()
    previous = pd.DataFrame(dict(right=t.animal_response.eq(1), miss=y.miss, win=win,
                                 fast=y.fast, rt=np.log1p(y.rt.where(y.response & y.rt.ge(0), 0)),
                                 left_p=t.reward_probabilityL, right_p=t.reward_probabilityR))
    prev = previous.astype(float).shift(1)
    out = pd.DataFrame(dict(minutes=(cue-cue[0])/60, log_wait=np.log1p(delay-start),
                            log_delay=np.log1p(cue-delay), log_interval=np.log1p(np.diff(cue, prepend=np.nan)),
                            contacts=contacts(licks, cue-.5, cue-.025)))
    for key in prev.columns:
        out['prev_'+key] = prev[key]
    for key in ('fast', 'miss', 'win'):
        out[key+'5'] = prev[key].rolling(5).mean()
    return out[BASE]


def features(rec, u, f):
    cue = f.cue.to_numpy()
    licks = np.sort(np.concatenate([rec.events(s+'_lick') for s in ('left', 'right')]))
    y = labels(rec)
    x = pd.concat([behavior(rec.trials, cue, licks, y), neural(rec, u, cue)], axis=1)
    assert np.isfinite(x.iloc[5:].to_numpy()).all()
    # Descriptors for reporting only. No selection or predictor may reference these.
    y['pre_contact'] = contacts(licks, cue-.5, cue) > 0
    y['early_contact'] = contacts(licks, cue, cue+.1) > 0
    return pd.concat([f[['order', 'id']], x, y[FLAGS]], axis=1)


def fit(train, target, test):
    """Train-only transforms and ridge fit. Keep constants at zero in both matrices."""
    mu, sd = train.mean(axis=0), train.std(axis=0)
    keep = np.ptp(train, axis=0) > 0
    sd[~keep] = 0

    def design(x):
        z = np.divide(x-mu, sd, out=np.zeros_like(x), where=keep)
        return np.column_stack([np.ones(len(x)), z.clip(-5, 5)])

    data = design(train)
    w = np.zeros(data.shape[1])
    w[0] = np.log((target.sum()+.5)/(len(target)-target.sum()+.5))

    def objective(beta):
        v = data @ beta
        loss = np.mean(np.logaddexp(0., v) - target*v) + .025*np.dot(beta[1:], beta[1:])
        g = data.T @ (expit(v)-target)/len(target)
        g[1:] += .05*beta[1:]
        return loss, g

    if np.ptp(target) != 0:
        result = minimize(objective, w, jac=True, method='L-BFGS-B',
                          options={'gtol': 1e-10, 'ftol': 1e-14, 'maxiter': 200})
        assert result.success and np.max(np.abs(result.jac)) < 1e-6, result.message
        w = result.x
    return design(test) @ w, mu, sd, w


def predict(f, key, folds, parameters):
    ix = f.order.to_numpy()
    y = f.fast.to_numpy(float)
    for s in range(100, len(f), 20):
        for kind, keep, extras in [('all', np.ones(len(f), bool), REGIONAL),
                                    ('responded', (f.usual_fast | f.slow).to_numpy(), ['primary'])]:
            train = np.flatnonzero((ix >= 5) & (ix < s-20) & keep)
            test = np.flatnonzero((ix >= s) & (ix < s+20) & keep)
            assert len(train) and train.max() < s-20 and not np.intersect1d(train, test).size
            fold = dict(**key, sample=kind, first=s)
            folds.append(dict(**fold, n_train=len(train), n_test=len(test), train_last=train[-1],
                              train_fast=int(y[train].sum()), test_fast=int(y[test].sum())))
            if not len(test):
                continue
            info = f.iloc[test][['order', 'id'] + FLAGS].assign(**fold)
            for name in ['behavior'] + extras:
                names = BASE if name == 'behavior' else BASE + [name]
                x = f[names].to_numpy(float)
                logits, mean, sd, beta = fit(x[train], y[train], x[test])
                parameters.append(dict(**fold, model=name, terms=['intercept']+names,
                                       means=mean.tolist(), scales=sd.tolist(), weights=beta.tolist()))
                info[name+'_logit'] = logits
                info[name+'_loss'] = np.logaddexp(0., logits) - y[test]*logits
                if name != 'behavior':
                    g = info[['order', 'id']+FLAGS+list(fold)+['behavior_logit', 'behavior_loss']].copy()
                    g['test'] = name if kind == 'all' else kind
                    g['aug_logit'], g['aug_loss'] = logits, info[name+'_loss']
                    g['gain'] = g.behavior_loss - g.aug_loss
                    yield g


def aggregate(pred, root, args):
    assert not pred.duplicated(['session', 'order', 'test']).any()
    keys = ['session', 'order', 'id']
    primary = pred[pred.test.eq('primary')]
    for name in REGIONAL[1:]:
        pd.testing.assert_frame_equal(primary[keys+['behavior_logit']].reset_index(drop=True),
                                      pred[pred.test.eq(name)][keys+['behavior_logit']].reset_index(drop=True))
    pd.testing.assert_frame_equal(primary.loc[primary.usual_fast | primary.slow, keys].reset_index(drop=True),
                                  pred.loc[pred.test.eq('responded'), keys].reset_index(drop=True))
    rng = np.random.default_rng(args.seed)
    rows, mice, summary = [], [], []
    for test, d in pred.groupby('test', sort=False):
        mouse_stats, mouse_boots = [], []
        for mouse, g in d.groupby('mouse'):
            rec_stats, boots = [], []
            for session, h in g.groupby('session'):
                blocks = h.groupby((h.order-100)//40).gain.agg(['sum', 'size'])
                a = blocks['sum'].to_numpy()
                n = blocks['size'].to_numpy()
                indices = rng.integers(len(n), size=(args.repeats, len(n)))
                boots.append(a[indices].sum(axis=1)/n[indices].sum(axis=1))
                stats = h[['behavior_loss', 'aug_loss', 'gain']].mean()
                rec_stats.append(stats)
                rows.append(dict(test=test, session=session, mouse=mouse, n=len(h), blocks=len(n),
                                 **h[FLAGS].sum().to_dict(), **stats.to_dict()))
            boot = np.mean(boots, axis=0)
            mouse_boots.append(boot)
            stats = pd.DataFrame(rec_stats).mean()
            mouse_stats.append(stats)
            mice.append(dict(test=test, mouse=mouse, sessions=len(rec_stats), n=len(g),
                             **g[FLAGS].sum().to_dict(), **stats.to_dict(),
                             low=np.quantile(boot, .025), high=np.quantile(boot, .975)))
        ms = pd.DataFrame(mouse_stats)
        assert len(ms) == 4 and g.mouse.nunique() == 1 and d.session.nunique() == 9
        for m in mice[-len(ms):]:
            m['omit_this_mouse'] = (ms.gain.sum()-m['gain'])/(len(ms)-1)
        boot = np.mean(mouse_boots, axis=0)
        summary.append(dict(test=test, n=len(d), **d[FLAGS].sum().to_dict(),
                            **ms.mean().to_dict(), low=np.quantile(boot, .025),
                            high=np.quantile(boot, .975), positive=int((ms.gain>0).sum()),
                            sign_p=mouse_p(ms.gain.to_numpy())))
    save(root, 'recordings', rows)
    save(root, 'mice', mice)
    totals = save(root, 'summary', summary)
    print(totals.to_csv(index=False, float_format='%.8g'), flush=True)


def verify(args, root, guard):
    assert (args.block, args.repeats, args.seed) == (20, 1999, 20261221)
    audit = get_inputs(args.jobs)['trial_clock']
    saved = read(audit)
    units = read(audit, 'roster')
    provenance = json.loads((audit/'sources.json').read_text())['meta']
    identities = {row['file']: row['identity'] for row in provenance}
    full, forecasts, folds, parameters, coverage = [], [], [], [], []
    for path in sorted(ACTIVE_H5_ROOT.glob('*.h5')):
        guard(root, args.reserve)
        with Recording(path) as rec:
            assert rec.identity == identities[path.name]
            key = dict(session=path.stem, mouse=str(rec.info['animal']))
            u = roster(rec)
            f = eligible(rec, u)
            q = saved[saved.session.eq(path.stem)]
            np.testing.assert_array_equal(u.global_unit_id, units.loc[units.session.eq(path.stem), 'global_unit_id'])
            np.testing.assert_array_equal(f[['order', 'id', 'include']], q[['order', 'id', 'include']])
            if not f.include.any():
                assert not f.regional.any()
                continue
            assert f.include.all()
            data = features(rec, u, f)
            np.testing.assert_array_equal(data[['fast', 'miss', 'early', 'bad']], q[['fast', 'miss', 'early', 'bad']])
            full.append(data.assign(**key))
            for split, d in [('all', data), ('warmup', data.iloc[:100]), ('scored', data.iloc[100:])]:
                coverage.append(dict(**key, split=split, n=len(d), **d[FLAGS].sum().to_dict(),
                                     cp=int(u.region.eq('CP').sum()), acb=int(u.region.eq('ACB').sum())))
            forecasts.extend(predict(data, key, folds, parameters))
    all_rows = pd.concat(full, ignore_index=True)
    pred = pd.concat(forecasts, ignore_index=True)
    assert len(all_rows) == saved.include.sum() == 4402
    cols = ['session', 'order', 'id']
    pd.testing.assert_frame_equal(all_rows.loc[all_rows.order.ge(100), cols].reset_index(drop=True),
                                  pred.loc[pred.test.eq('primary'), cols].reset_index(drop=True))
    assert np.isfinite(pred[['behavior_loss', 'aug_loss', 'gain']]).all().all()
    for name, table in [('predictions', pred), ('features', all_rows)]:
        table.to_csv(root/(name+'.csv'), mode='x', float_format='%.17g', index=False)
    save(root, 'coverage', coverage)
    save(root, 'folds', folds)
    with (root/'parameters.json').open('x') as f:
        json.dump(parameters, f, allow_nan=False)
    aggregate(pred, root, args)
