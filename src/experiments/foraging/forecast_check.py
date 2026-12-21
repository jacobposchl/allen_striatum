"""Independent reconstruction and numerical checks of the frozen forecast protocol."""
from bisect import bisect_left
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit

from src.data.io import ACTIVE_H5_ROOT
from src.data.recording import Recording
from .audit import count, digest
from .behavior import save
from .eligibility import get_inputs, read

NAMES = ['minutes', 'log_wait', 'log_delay', 'log_interval', 'contacts',
         'prev_right', 'prev_miss', 'prev_win', 'prev_fast', 'prev_rt',
         'prev_left_p', 'prev_right_p', 'fast5', 'miss5', 'win5']
TESTS = ['primary', 'guarded', 'detrended', 'lag', 'responded']


def boundary_test():
    from .trial_clock import labels
    from .prospective import neural, fit
    t = pd.DataFrame(dict(goCue_start_time=[1.]*6, animal_response=[0, 1, 0, 1, 0, 2],
                          reward_outcome_time=[.999, 1., 1.1, np.nextafter(1.2, 1.), 1.2, 1.08]))
    trains = [np.array([.8, .9, .95, .975, 1., 1.01]), np.array([1., 1.01])]
    rec = SimpleNamespace(trials=t, spikes=lambda row: trains[row])
    lab = labels(rec)
    assert lab.fast.tolist() == [False, True, True, True, False, False]
    assert lab.early.sum() == lab.bad.sum() == lab.slow.sum() == lab.miss.sum() == 1
    u = pd.DataFrame(dict(region=['CP', 'ACB'], source_unit_row=[0, 1]))
    z = neural(rec, u, np.array([1.]))
    np.testing.assert_allclose(z[['primary', 'guarded']].to_numpy(), [[30., 30.]])
    # A predictor constant in training cannot contribute on a changed test row.
    v, _, sd, _ = fit(np.ones((12, 1)), np.tile([0., 1.], 6), np.array([[0.], [1e6]]))
    np.testing.assert_allclose(v, 0., atol=1e-12)
    assert sd[0] == 0


def rebuild(rec, u):
    """Build each row before appending its registration, side or outcome to history."""
    t = rec.trials
    c = t.goCue_start_time.to_numpy(float)
    licks = sorted([*rec.events('left_lick'), *rec.events('right_lick')])
    contrasts = np.zeros((len(t), 2))
    for region, sign in [('ACB', -1), ('CP', 1)]:
        trains = [rec.spikes(int(row)) for row in u.loc[u.region.eq(region), 'source_unit_row']]
        assert len(trains) >= 3
        ref = count(trains, c, -.200, -.100)
        for idx, (a, b) in enumerate([(-.025, 0.), (-.050, -.025)]):
            contrasts[:, idx] += sign*(count(trains, c, a, b)-ref).mean(axis=1)
    history, rows = [], []
    for i, r in enumerate(t.itertuples(index=False)):
        now = c[i]
        row = dict(order=i, id=r.id, primary=contrasts[i, 0], guarded=contrasts[i, 1])
        if i >= 5:
            last = history[-1]
            assert last['end'] < now and last['stop'] <= r.start_time
            x = [(now-c[0])/60, math.log1p(r.delay_start_time-r.start_time),
                 math.log1p(now-r.delay_start_time), math.log1p(now-c[i-1]),
                 bisect_left(licks, now-.025)-bisect_left(licks, now-.5),
                 last['right'], last['miss'], last['win'], last['fast'], last['rt'],
                 last['left_p'], last['right_p']]
            x.extend(sum(h[k] for h in history[-5:])/5 for k in ('fast', 'miss', 'win'))
            row.update(zip(NAMES, x))
            row['lag'] = contrasts[i-1, 0]
            row['detrended'] = contrasts[i, 0]-contrasts[max(0, i-20):i, 0].mean()
        # The prediction features for i are now fixed. Read current truth last.
        when = r.reward_outcome_time
        miss = r.animal_response == 2
        fast = not miss and now <= when < now+.2
        early = fast and when < now+.1
        bad = not miss and when < now
        slow = not miss and when >= now+.2
        win = bool(r.rewarded_historyL or r.rewarded_historyR)
        row.update(miss=miss, fast=fast, early=early, bad=bad, slow=slow,
                   usual_fast=fast and not early, response_sample=slow or (fast and not early),
                   pre_contact=bisect_left(licks, now)>bisect_left(licks, now-.5),
                   early_contact=bisect_left(licks, now+.1)>bisect_left(licks, now))
        rows.append(row)
        history.append(dict(right=r.animal_response == 1, miss=miss, win=win, fast=fast,
                            rt=math.log1p(when-now) if not miss and when>=now else 0.,
                            left_p=r.reward_probabilityL, right_p=r.reward_probabilityR,
                            stop=r.stop_time, end=r.stop_time if miss else when+(r.reward_delay if win else 0.)))
    return pd.DataFrame(rows)


def newton(x, y, test, archived):
    """Separate unpenalized intercept and solve the penalized score by Newton steps."""
    center = np.average(x, axis=0)
    scale = np.sqrt(np.mean((x-center)**2, axis=0))
    scale[np.all(x == x[0], axis=0)] = 0
    np.testing.assert_allclose(center, archived['means'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(scale, archived['scales'], atol=1e-10, rtol=0)
    used = scale > 0
    z = (np.vstack([x, test])[:, used] - center[used])/scale[used]
    z = np.c_[np.ones(len(z)), np.clip(z, -5., 5.)]
    design = z[:len(y)]
    w = np.zeros(z.shape[1])
    ridge = np.diag([0.]+[.05*len(y)]*(len(w)-1))
    if y.min() == y.max():
        w[0] = math.log((y.sum()+.5)/(len(y)-y.sum()+.5))
    else:
        for _ in range(50):
            p = expit(design @ w)
            score = design.T @ (p-y) + ridge @ w
            if max(abs(score)) < 1e-9:
                break
            hess = design.T @ ((p*(1-p))[:, None]*design) + ridge
            w -= np.linalg.solve(hess, score)
        else:
            raise RuntimeError('Independent Newton fit did not converge')
    old = np.asarray(archived['weights'])
    assert (old[1:][~used] == 0).all()
    np.testing.assert_allclose(w, old[np.r_[True, used]], atol=5e-6, rtol=0)
    return z[len(y):] @ w


def validate_recording(f, pred, folds, params):
    y = f.fast.to_numpy(float)
    max_err, max_loss, fits = 0., 0., 0
    firsts = list(range(100, len(f), 20))
    for sample in ('all', 'responded'):
        expected = np.arange(100, len(f))
        allowed = np.ones(len(f), bool)
        tests = TESTS[:-1]
        if sample == 'responded':
            allowed = f.response_sample.to_numpy()
            expected = expected[allowed[expected]]
            tests = ['responded']
        sub = folds[folds['sample'].eq(sample)].set_index('first', verify_integrity=True)
        assert list(sub.index) == firsts
        for test in tests:
            p = pred[pred.test.eq(test)].sort_values('order')
            np.testing.assert_array_equal(p.order, expected)
            for k in ['id', 'fast', 'bad', 'early', 'miss', 'slow', 'usual_fast', 'pre_contact', 'early_contact']:
                np.testing.assert_array_equal(p[k], f[k].to_numpy()[expected])
        for s in firsts:
            a = np.arange(5, s-20)
            b = np.arange(s, min(s+20, len(f)))
            a, b = a[allowed[a]], b[allowed[b]]
            v = sub.loc[s]
            assert (v.n_train, v.n_test, v.train_last) == (len(a), len(b), a[-1])
            assert (v.train_fast, v.test_fast) == (y[a].sum(), y[b].sum())
            assert a[-1]+20 < s and s-5 > a[-1]
            if not len(b):
                continue
            assert b[0]-a[-1] > 20
            logits = {}
            for name in ['behavior'] + (['primary'] if sample=='responded' else tests):
                terms = NAMES if name == 'behavior' else NAMES+[name]
                archived = params.pop((sample, s, name))
                assert archived['terms'] == ['intercept']+terms
                x = f[terms].to_numpy(float)
                logits[name] = newton(x[a], y[a], x[b], archived)
                fits += 1
            for test in tests:
                p = pred[pred.test.eq(test) & pred['first'].eq(s)].sort_values('order')
                np.testing.assert_array_equal(p.order, b)
                for prefix, name in [('behavior', 'behavior'), ('aug', 'primary' if sample=='responded' else test)]:
                    z = logits[name]
                    loss = -np.log(expit(np.where(y[b], z, -z)))
                    max_err = max(max_err, np.max(abs(z-p[prefix+'_logit'].to_numpy())))
                    max_loss = max(max_loss, np.max(abs(loss-p[prefix+'_loss'].to_numpy())))
                np.testing.assert_allclose(p.behavior_loss-p.aug_loss, p.gain, atol=1e-12, rtol=0)
    assert not params and max_err < 1e-5 and max_loss < 1e-5
    return dict(fits=fits, blocks=len(firsts), max_logit_error=max_err, max_loss_error=max_loss,
                first_train=75, raw_gap=20, n_test=len(f)-100)


def confirm_totals(path, data, root):
    """Recompute losses from saved probabilities and replay the clustered draws."""
    rng = np.random.default_rng(20261221)
    rows = []
    mice = read(path, 'mice').set_index(['test', 'mouse'], verify_integrity=True)
    totals = read(path, 'summary').set_index('test', verify_integrity=True)
    for name in TESTS:
        p = data[data.test.eq(name)].copy()
        p['direct'] = np.log(expit(np.where(p.fast, p.aug_logit, -p.aug_logit))) - np.log(
            expit(np.where(p.fast, p.behavior_logit, -p.behavior_logit)))
        np.testing.assert_allclose(p.direct, p.gain, atol=1e-12, rtol=0)
        scores = p.groupby(['mouse', 'session']).direct.mean().groupby('mouse').mean()
        draws = {}
        for (mouse, session), g in p.groupby(['mouse', 'session']):
            groups = [h.direct.to_numpy() for _, h in g.groupby((g.order-100)//40)]
            n = len(groups)
            sampled = rng.choice(n, size=(1999, n), replace=True)
            weights = np.stack([np.count_nonzero(sampled == j, axis=1) for j in range(n)], axis=1)
            resampled = (weights @ [sum(h) for h in groups])/(weights @ [len(h) for h in groups])
            draws.setdefault(mouse, []).append(resampled)
        all_draws = []
        for mouse, gain in scores.items():
            d = mice.loc[(name, mouse)]
            boot = np.mean(draws[mouse], axis=0)
            all_draws.append(boot)
            np.testing.assert_allclose([gain, scores.drop(mouse).mean(), *np.percentile(boot, [2.5, 97.5])],
                                       [d.gain, d.omit_this_mouse, d.low, d.high], atol=1e-11, rtol=0)
        target = totals.loc[name]
        low, high = np.percentile(np.mean(all_draws, axis=0), [2.5, 97.5])
        np.testing.assert_allclose([scores.mean(), low, high], [target.gain, target.low, target.high],
                                   atol=1e-11, rtol=0)
        rows.append(dict(test=name, gain=scores.mean(), low=low, high=high, rows=len(p),
                         positive_recordings=int((p.groupby('session').direct.mean()>0).sum())))
    save(root, 'reconstruction', rows)


def figure(path, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    font = 'Segoe UI' if 'Segoe UI' in {f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans'
    plt.rcParams.update({'font.family': font, 'font.size': 11, 'text.color': '#223648',
                         'axes.edgecolor': '#46596a', 'axes.labelcolor': '#223648',
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'xtick.color': '#46596a', 'ytick.color': '#46596a'})
    m = read(path, 'mice')
    summary = read(path, 'summary').set_index('test').loc[TESTS]
    fig, ax = plt.subplots(figsize=(11.2, 4.8), layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#d6dfe5', lw=.7)
    ax.axhline(0, color='#46596a', lw=.9)
    ax.axvline(3.5, color='#d6dfe5', ls='--', lw=.9)
    x = np.arange(len(TESTS))
    ys = [summary.low, summary.high]
    palette = ['#684893', '#397a5a', '#b55d32', '#427baa']
    for j, (mouse, g) in enumerate(m.groupby('mouse')):
        y = g.set_index('test').loc[TESTS].gain
        ys.append(y)
        ax.scatter(x+[-.20, -.10, .10, .20][j], y, s=42, alpha=.7, lw=0,
                   color=palette[j], label=mouse, zorder=2)
    ax.errorbar(x, summary.gain, yerr=[summary.gain-summary.low, summary.high-summary.gain],
                fmt='D', ms=5, color='#223648', capsize=4, lw=1.3, zorder=3,
                label='Equal-mouse mean and conditional 95% block interval')
    ax.set_xticks(x, ['Final 25 ms', '25 ms guard', 'Drift adjusted', 'Previous trial', 'Responses only\n≥100 ms'])
    ax.set_xlim(-.52, 4.52)
    lo, hi = np.min(ys), np.max(ys)
    ax.set_ylim(lo-.13*(hi-lo), hi+.13*(hi-lo))
    ax.set_ylabel('Reduction in log loss (nats per trial)')
    ax.tick_params(direction='out')
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    legend = fig.legend(frameon=False, ncol=5, loc='outside upper center', columnspacing=1.25,
                        handletextpad=.3, fontsize=10)
    fig.canvas.draw()
    for values in ys:
        assert np.all((values > ax.get_ylim()[0]) & (values < ax.get_ylim()[1]))
    labels = [v.get_window_extent() for v in ax.get_xticklabels()]
    assert all(not a.overlaps(b) for a, b in zip(labels, labels[1:]))
    for box in labels + [legend.get_window_extent(), ax.get_tightbbox(fig.canvas.get_renderer())]:
        assert all(fig.bbox.contains(*pt) for pt in box.get_points())
    out = root/'forecast_gain.png'
    with out.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=180)
    plt.close(fig)
    with Image.open(out) as im:
        im.load()
        assert np.asarray(im).std()>1
        print('Figure checked', out.name, im.size, font, digest(out), flush=True)


def verify(args, root, guard):
    boundary_test()
    paths = get_inputs(args.jobs)
    path = paths['prospective']
    clock = paths['trial_clock']
    assert json.loads((path/'settings.json').read_text())['jobs'] == [clock.parent.parent.name]
    saved = read(path, 'features')
    pred = read(path, 'predictions')
    folds = read(path, 'folds')
    params = json.loads((path/'parameters.json').read_text())
    units = read(clock, 'roster')
    source = json.loads((clock/'sources.json').read_text())['meta']
    identities = {s['file']: s['identity'] for s in source}
    checks = []
    for session, g in saved.groupby('session'):
        guard(root, args.reserve)
        with Recording(ACTIVE_H5_ROOT/(session+'.h5')) as rec:
            assert rec.identity == identities[rec.path.name]
            f = rebuild(rec, units[units.session.eq(session)])
            assert len(g) == len(f)
            for col in ['order', 'id', 'fast', 'bad', 'early', 'miss', 'slow', 'usual_fast',
                        'pre_contact', 'early_contact']:
                np.testing.assert_array_equal(f[col], g[col])
            for col in NAMES + TESTS[:-1]:
                start = 0 if col in ('primary', 'guarded') else 5
                np.testing.assert_allclose(f[col].to_numpy(float)[start:], g[col].to_numpy(float)[start:],
                                           atol=1e-10, rtol=0)
            models = {(a['sample'], a['first'], a['model']): a for a in params if a['session']==session}
            result = validate_recording(f, pred[pred.session.eq(session)], folds[folds.session.eq(session)], models)
            checks.append(dict(session=session, mouse=str(rec.info['animal']), **result))
    checks = save(root, 'checks', checks)
    assert len(checks)==9 and checks.n_test.sum()==3502 and checks.fits.sum()==len(params)
    assert len(pred)==4*3502+3074
    confirm_totals(path, pred, root)
    print('All IDs, pre-cue inputs, outcomes, folds, parameters, held-out losses and clustered intervals checked',
          dict(fits=int(checks.fits.sum()), blocks=int(checks.blocks.sum()),
               max_logit_error=float(checks.max_logit_error.max()),
               max_loss_error=float(checks.max_loss_error.max())), flush=True)
    save(root, 'verified_inputs', [dict(file=p.name, sha256=digest(p)) for p in sorted(path.iterdir())
                                   if p.is_file()])
    guard(root, args.reserve)
    figure(path, root)
