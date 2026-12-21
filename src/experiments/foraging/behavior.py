"""Observable behavior, calendar time and original-trial dependence, without latent states."""
import hashlib

import numpy as np
import pandas as pd

from .checks import REFERENCE
from .contrasts import evaluate, mouse_p
from .observations import contacts


def run(s, tests):
    t, raw = s.t, s.rec.trials
    domain = s.rec.intervals('behavior') - s.origin
    t['minutes'] = (t.cue-domain[0, 0])/60
    t['span'] = (domain[-1, 1]-domain[0, 0])/60
    t['progress'] = t.minutes/t.span
    assert t.progress.between(0, 1, inclusive='left').all()
    t['third'] = (3*t.progress).astype(int)
    t['five_min'] = (t.minutes//5).astype(int)
    t['block'] = t.stored_trial_index//tests.block
    t['foreperiod'] = t.cue-t.start_time
    t['delay'] = t.cue-(raw.delay_start_time-s.origin)
    assert (t.delay.gt(0) & t.foreperiod.ge(t.delay)).all()
    t['auto'] = t.auto_waterL.eq(1) | t.auto_waterR.eq(1)
    t['miss'] = ~t.responded
    t['won'] = t.responded & t.rewarded.eq(1)
    t['omission'] = t.responded & t.rewarded.eq(0)
    assert (t.won | t.omission | t.miss).all() and not (t.miss & t.rewarded.eq(1)).any()
    latency = raw.reward_outcome_time-s.origin-t.cue
    t['reg_rt'] = latency.where(t.responded & latency.between(0, t.response_duration))
    t['rt_gap'] = abs(t.rt-t.reg_rt)
    t['run'] = t[['pL', 'pR']].diff().ne(0).any(axis=1).cumsum()
    assert t[['pL', 'pR']].notna().all().all()
    t['window_end'] = np.minimum(t.stop_time, t.cue+t.response_duration)
    for key, a, b in [('before', t.start_time, t.cue), ('in', t.cue, t.window_end),
                      ('after', t.window_end, t.stop_time)]:
        t['lick_'+key] = contacts(s.licks, a, b)
        t['miss_'+key] = t.miss & t['lick_'+key].gt(0)
    assert t.trial_licks.eq(t.lick_before+t.lick_in+t.lick_after).all()
    # Accumulate available seconds in behavior domain, clipped at adjacent cues.
    for key, a, b in [('pre', -.5, 0.), ('post', 0., 1.)]:
        total = seconds = 0
        for lo, hi in domain:
            left = np.maximum(t.cue+a, lo)
            right = np.maximum(left, np.minimum(np.minimum(t.cue+b, hi), t.next_cue))
            total = total + contacts(s.licks, left, right)
            seconds = seconds + (right-left)
        t[key+'_count'], t[key+'_sec'] = total, seconds
    t['past_ok'] = t.valid.shift().rolling(5).min().eq(1)
    t['won5'] = t.won.shift().rolling(5).mean()
    t['miss5'] = t.miss.shift().rolling(5).mean()
    t['quiet_long'] = (contacts(s.licks, t.cue-.5, t.cue+.2) == 0) & s.support(t.cue-.5, t.cue+.2)
    t['cue_window'] = (s.support(t.cue-.5, t.cue+.1) & t.cue.add(.1).le(t.stop_time)
                       & t.cue.sub(.5).ge(t.start_time))
    t['pair_window'] = s.support(t.cue-1., t.choice)
    t['pair_silence'] = contacts(s.licks, t.cue-1., t.choice) == 0
    t['has_speed'] = s.speed is not None
    t['day'] = s.mouse+' · '+str(s.rec.info['session'])[:10]


def save(root, name, data):
    df = pd.DataFrame(data)
    df.to_csv(root/(name+'.csv'), mode='x', index=False, float_format='%.12g')
    return df


def reconcile(t, root):
    paths = [REFERENCE/'behavior_annotations/trial_annotations.csv',
             REFERENCE/'trial_lick_counts/trial_lick_counts.csv']
    a, b = [pd.read_csv(p) for p in paths]
    assert len(t) == len(a) == len(b)
    for reference, old, new, columns in [
        (a, ['recording', 'source_trial_row'], ['session', 'stored_trial_index'],
         [('animal_response', 'side'), ('elapsed_minutes', 'minutes'), ('response_latency_s', 'reg_rt'),
          ('reward_probabilityL', 'pL'), ('reward_probabilityR', 'pR'), ('autowater', 'auto')]),
        (b, ['session', 'trial_index'], ['day', 'stored_trial_index'],
         [('animal_response', 'side'), ('trial_id', 'id'), ('rewarded', 'won'), ('lick_count', 'trial_licks')])
    ]:
        r = reference.set_index(old, verify_integrity=True).loc[pd.MultiIndex.from_frame(t[new])]
        for x, y in columns:
            np.testing.assert_allclose(r[x].to_numpy(float), t[y].to_numpy(float), atol=1e-8)
    save(root, 'historical_checks', [dict(source=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                          rows=len(t)) for p in paths])


def summary(g):
    return dict(n=len(g), choices=g.responded.sum(), wins=g.won.sum(), omissions=g.omission.sum(),
                misses=g.miss.sum(), miss_pct=100*g.miss.mean(), rt_n=g.reg_rt.count(),
                median_ms=1000*g.reg_rt.median() if g.reg_rt.count() else np.nan,
                win_pct=100*g.rewarded[g.responded].mean(),
                left_pct=100*g.side[g.responded].eq(0).mean(), auto=g.auto.sum(),
                pre_hz=g.pre_count.sum()/g.pre_sec.sum(), post_hz=g.post_count.sum()/g.post_sec.sum(),
                pre_sec=g.pre_sec.sum(), post_sec=g.post_sec.sum(), miss_before=g.miss_before.sum(),
                miss_in=g.miss_in.sum(), miss_after=g.miss_after.sum(),
                miss_contacts=(g.miss & g.trial_licks.gt(0)).sum(), delay=g.delay.median(),
                foreperiod=g.foreperiod.median(), valid=g.valid.sum(),
                span=g.span.iloc[0] if g.session.nunique()==1 else np.nan,
                paired_rt=g.rt_gap.count(), max_err_ms=1000*g.rt_gap.max())


def residual(x, z):
    arr = np.asarray(x, float)
    return arr - z @ np.linalg.lstsq(z, arr, rcond=1e-9)[0]


def slopes(g, signs, draws):
    states = pd.get_dummies(g.groupby(['pL', 'pR']).ngroup(),
                            drop_first=True, dtype=float).to_numpy()
    state = np.column_stack([np.ones(len(g)), states])
    full = np.column_stack([state, np.log1p(g.delay), np.log1p(g.foreperiod), g.prior_reward,
                            g.prior_response, g.prior_ipsi, g.miss5, g.won5])
    rows, joint = [], []
    for mode, z in [('raw', state[:, :1]), ('schedule', state), ('history', full)]:
        for name, y in [('miss_pp', 100*g.miss), ('log_ms', np.log(1000*g.reg_rt.where(g.reg_rt.gt(0))))]:
            mask = (g.past_ok & g.valid & ~g.auto & y.notna()).to_numpy()
            x = residual(g.progress[mask], z[mask])
            r = residual(y[mask], z[mask])
            assert x @ x > .1
            scores = np.bincount(g.block[mask], x*r/(x@x), minlength=signs.shape[1])
            effect = signs @ scores
            draws.setdefault((mode, name, g.mouse.iloc[0]), []).append(effect)
            rows.append(dict(model=mode, outcome=name, n=mask.sum(), slope=effect[0],
                             p_block=evaluate(effect, True), remaining_time_ss=x@x,
                             max_block_weight=np.bincount(g.block[mask], x*x/(x@x)).max()))
            if name == 'miss_pp':
                miss = pd.Series(r, index=g.index[mask])
            else:
                rt = pd.Series(r, index=g.index[mask])
        # Only sufficiently observed local blocks. No latency assigned to misses.
        for remove in [False, True]:
            mm = miss - (g.progress.loc[miss.index]*rows[-2]['slope'] if remove else 0)
            rr = rt - (g.progress.loc[rt.index]*rows[-1]['slope'] if remove else 0)
            if remove:
                # Refit the nuisance columns after subtracting the time contribution.
                mm[:] = residual(mm, z[g.index.isin(mm.index)])
                rr[:] = residual(rr, z[g.index.isin(rr.index)])
            m = mm.groupby(g.block).agg(['size', 'mean'])
            d = rr.groupby(g.block).agg(['size', 'mean'])
            select = m.index[(m['size'] >= 10) & d['size'].reindex(m.index).ge(5)]
            u, v = m.loc[select, 'mean'], d.loc[select, 'mean']
            joint.append(dict(model=mode, detrend=remove, blocks=len(select),
                              r=u.corr(v) if min(u.std(), v.std()) > 1e-9 else np.nan))
    return rows, joint


def schedule_match(g):
    supported = []
    for (l, r), h in g.groupby(['pL', 'pR']):
        a, b = h[h.third == 0], h[h.third == 2]
        if min(a.reg_rt.count(), b.reg_rt.count()) < 5:
            continue
        supported.append(dict(pL=l, pR=r, early=len(a), late=len(b), weight=min(len(a), len(b)),
                              ms=1000*(b.reg_rt.median()-a.reg_rt.median()),
                              miss_pp=100*(b.miss.mean()-a.miss.mean())))
    return supported


def figure(root, t, blocks, output='time_course.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from PIL import Image

    plt.rcParams.update({'font.family': 'Segoe UI' if 'Segoe UI' in {
        f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans',
        'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'text.color':'#223648','axes.edgecolor':'#46596a','axes.labelcolor':'#223648',
        'xtick.color':'#46596a','ytick.color':'#46596a','grid.color':'#d6dfe5'})
    fig, axes = plt.subplots(11, 5, figsize=(15, 13), layout='constrained', sharex=True, sharey='col')
    fields = ['median_ms', 'miss_pct', 'post_hz', 'win_pct']
    titles = ['Reward probability', 'Median latency (ms)', 'Misses (%)', '0–1 s licks/s', 'Reward / choices (%)']
    limits = [None, (-15, np.ceil(blocks.median_ms.max()/50)*50+15), (-4,104),
              (-.3, np.ceil(blocks.post_hz.max())+.3), (-4,104)]
    handles = [Line2D([],[],color='#684893',label='Left schedule'),
               Line2D([],[],color='#ae541c',ls='--',label='Right schedule'),
               Line2D([],[],color='#46596a',marker='|',ls='',label='Schedule change'),
               Line2D([],[],color='#166c78',marker='.',label='Five-minute bin'),
               Line2D([],[],color='#ae541c',marker='x',ls='',label='No choice')]
    fig.legend(handles=handles,loc='outside upper center',ncol=5,frameon=False)
    ranges = []
    for i, (session, g) in enumerate(t.groupby('session')):
        b = blocks[blocks.session == session]
        axes[i, 0].set_ylabel(g.day.iloc[0].replace(' · ', '\n')+f'\nn = {len(g)}', rotation=0, ha='right', va='center')
        for col, ax in enumerate(axes[i]):
            if i == 0:
                ax.set_title(titles[col], loc='left')
            if i == 10:
                ax.set_xlabel('Elapsed minutes')
            ax.grid(axis='y',lw=.55)
            ax.set_axisbelow(True)
            changes = g.loc[g.run.diff().eq(1), 'minutes']
            ax.plot(changes, [.98]*len(changes), '|', color='#46596a', markersize=4,
                    transform=ax.get_xaxis_transform(), clip_on=False)
            if col == 0:
                ax.step(g.minutes, g.pL, where='post', color='#684893', lw=1.4)
                ax.step(g.minutes, g.pR, where='post', color='#ae541c', ls='--', lw=1.4)
                ax.set_ylim(-.03, 1.03)
            else:
                series = b[fields[col-1]]
                line, = ax.plot(b.minute, series, '.-', color='#166c78', lw=1.2)
                ax.set_ylim(*limits[col])
                missing = b[series.isna()]
                if len(missing):
                    assert missing.choices.eq(0).all()
                    ax.plot(missing.minute, [.5]*len(missing),'x', color='#ae541c',
                            transform=ax.get_xaxis_transform())
                ranges.append((ax, line))
            ax.set_xlim(-1, t.span.max()+1.5)
    fig.canvas.draw()
    for ax, line in ranges:
        points = line.get_xydata()
        xy = ax.transData.transform(points[np.isfinite(points).all(axis=1)])
        assert all(ax.bbox.contains(*point) for point in xy)
    path = root/output
    with path.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=160)
    plt.close(fig)
    with Image.open(path) as im:
        im.verify()


def describe(t, root, args):
    reconcile(t, root)
    save(root, 'all', [summary(t)])
    save(root, 'schedule', [dict(pL=l, pR=r, recordings=g.session.nunique(), mice=g.mouse.nunique(),
                                 **summary(g)) for (l, r), g in t.groupby(['pL', 'pR'])])
    for interval in ['third', 'five_min', 'run']:
        rows = []
        for (mouse, session, k), g in t.groupby(['mouse', 'session', interval]):
            row = dict(mouse=mouse, session=session, interval=k, minute=g.minutes.mean(),
                       first=g.minutes.min(), last=g.minutes.max(), **summary(g))
            if interval == 'run':
                row.update(pL=g.pL.iloc[0], pR=g.pR.iloc[0], start_index=g.stored_trial_index.min())
            rows.append(row)
        table = save(root, interval, rows)
        if interval == 'five_min':
            figure(root, t, table)
    rng = np.random.default_rng(args.seed)
    draws, regs, pairs, joint, delta = {}, [], [], [], []
    for (mouse, session), g in t.groupby(['mouse', 'session']):
        key = dict(mouse=mouse, session=session, day=g.day.iloc[0])
        signs = rng.choice([-1., 1.], (args.repeats+1, int(g.block.max())+1))
        signs[0] = 1.
        rows, corr = slopes(g, signs, draws)
        regs.extend([{**key, **r} for r in rows])
        joint.extend([{**key, **r} for r in corr])
        common = schedule_match(g)
        pairs.extend([{**key, **r} for r in common])
        a, b = [summary(g[g.third == k]) for k in [0, 2]]
        diff = {f:b[f]-a[f] for f in ['median_ms', 'miss_pct', 'pre_hz', 'post_hz', 'win_pct']}
        w = [r['weight'] for r in common]
        adj = {f: np.average([r[f] for r in common], weights=w) if w else np.nan
               for f in ['ms', 'miss_pp']}
        delta.append(dict(**key, n=len(g), span=g.span.iloc[0], states=g.groupby(['pL','pR']).ngroups,
                          changes=g.run.max()-1, **diff, supported=len(w), weight=sum(w), **adj,
                          local=corr[2]['r'], detrended=corr[3]['r'], adjusted=corr[-1]['r']))
    save(root, 'matched', pairs)
    save(root, 'slopes', regs)
    save(root, 'local', joint)
    changes = save(root, 'changes', delta)
    d = changes.groupby('mouse').mean(numeric_only=True)
    d['overlap'] = changes.groupby('mouse').ms.count()
    save(root, 'animal_changes', d.reset_index())
    pooled, animals = {}, []
    for (model, outcome, mouse), values in draws.items():
        x = np.mean(values, axis=0)
        pooled.setdefault((model, outcome), []).append(x)
        animals.append(dict(mouse=mouse, model=model, outcome=outcome, slope=x[0],
                            p_block=evaluate(x, True)))
    save(root, 'animal_models', animals)
    save(root, 'models', [dict(model=k, outcome=h, slope=np.mean(v, axis=0)[0],
                               p_block=evaluate(np.mean(v, axis=0), True),
                               p_mouse=mouse_p(np.asarray(v)[:, 0])) for (k,h), v in pooled.items()])
