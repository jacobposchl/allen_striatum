"""Trace selected trial IDs, including both members of each saved pair."""
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data.io import ACTIVE_H5_ROOT
from .audit import digest
from .behavior import save

KEY = ['session', 'stored_trial_index', 'id']
# Task, mask, region, pairing source, reported metric.
ENDPOINTS = [
    ('timing', 'choice', 'all', None, 'signed_hz'),
    ('history', 'prior', 'CP', None, 'product_hz2'),
    ('consumption', 'recovery', 'ACB', None, 'signed_hz'),
    ('stopping', 'stop_change', 'ACB', 'stop', 'signed_hz'),
    ('cue', 'engagement', 'ACB', None, 'signed_hz'),
    ('cue', 'quiet', 'ACB', None, 'signed_hz'),
    ('regional', 'base', 'ACB_minus_CP', 'base', 'signed_hz'),
    ('movement', 'motor', 'ACB_minus_CP', 'motor', 'signed_hz')]


def get_inputs(jobs):
    paths = {}
    for job in jobs:
        assert re.fullmatch('[0-9a-f]{32}', job)
        p = Path('/home/jposchl/eden-runs/allen_striatum') / job / 'output/foraging'
        cfg = json.loads((p/'settings.json').read_text())
        assert cfg['job'] == job and cfg['inputs'] == str(ACTIVE_H5_ROOT)
        assert cfg['gap'] == .5 and cfg['block'] == 20 and cfg['task'] not in paths
        paths[cfg['task']] = p
    return paths


def read(p, name='trials'):
    return pd.read_csv(p/(name+'.csv'), dtype={'mouse': str}, float_precision='round_trip')


def expected_flags(t, name, original, bounds):
    from .observations import covered
    f = dict(cue=t.cue.notna(), known_response=t.side.isin([0, 1, 2]))
    if name not in ('engagement', 'quiet'):
        f.update(choice=t.responded, choice_lick=t.choice_lick_status.eq('matched'),
                 outcome=t.responded & t.rewarded.isin([0, 1]),
                 latency=t.rt.between(0, t.response_duration+.01))
    f['task_audit'] = t.valid
    if name in ('choice', 'recovery', 'stop_change'):
        f.update(bout=t.bout_status.eq('included'), isolated_window=t.isolated)
    if name == 'choice':
        f.update(first_window=covered(bounds, t.choice-.2, t.choice+.2), previous=t.prior_valid, speed=~t.has_speed | t.choice_speed.notna())
        ok = pd.DataFrame(f).all(axis=1)
        cells = pd.crosstab(t.condition[ok], t.late[ok]).reindex(index=range(4), columns=[0,1], fill_value=0)
        f['side_reward_support'] = t.condition.isin(cells.index[cells.min(axis=1) >= 8])
    if name == 'prior':
        # Use original behavior bounds, not trial start, for the pre-cue neural window.
        f.update(previous=t.prior_response, two_back=t.valid.shift(2, fill_value=False),
                 separation=t.since_choice.gt(.5), window=covered(bounds, t.cue-.5, t.cue),
                 speed=~t.has_speed | t.precue_speed.notna())
        ok = pd.DataFrame(f).all(axis=1)
        cells = pd.crosstab(t.prior_ipsi[ok], t.ipsi[ok]).reindex(index=[0,1], columns=[0,1], fill_value=0)
        f['transition_support'] = cells.min().min() >= 8
    if name in ('stop_change', 'recovery'):
        f.update(reward=t.won)
        if name == 'recovery':
            f['interior'] = original.mid.notna()
        else:
            f['long_bout'] = t.duration.ge(.6-1e-8)
    if name in ('engagement', 'quiet'):
        f.update(history5=t.past_ok, silence=t.early_licks.eq(0), window=t.cue_window,
                 speed=~t.has_speed | t.cue_speed.notna())
        ok = pd.DataFrame(f).all(axis=1)
        both = t.loc[ok].groupby('block').responded.agg(['size','sum'])
        f['mixed_block'] = t.block.isin(both.index[(both['sum'] >= 2) & (both['size'] > both['sum'])])
        if name == 'quiet':
            f.update(long_silence=t.quiet_long)
    if name in ('base', 'motor'):
        f.update(previous=t.prior_response, minimum_rt=t.rt.ge(.1), foreperiod=t.foreperiod.ge(1.),
                 silence=t.pair_silence, window=t.pair_window, speed=~t.has_speed | t.precue_speed.notna())
        if name == 'motor':
            f.update(next_lick=original.next_gap.between(.06-1e-9,.25+1e-9),
                     extended=t.choice.add(.4).le(t.stop_time))
    return pd.DataFrame(f, index=t.index)


def numbers(g):
    return dict(n=len(g), recordings=g.session.nunique(), mice=g.mouse.nunique(),
                choices=g.responded.sum(), left=g.side.eq(0).sum(), right=g.side.eq(1).sum(),
                rewarded=g.won.sum(), omissions=g.omission.sum(), misses=g.miss.sum(),
                early=g.third.eq(0).sum(), middle=g.third.eq(1).sum(), late=g.third.eq(2).sum(),
                progress=g.progress.mean(), rt_n=g.reg_rt.count(),
                ms=1000*g.reg_rt.dropna().median() if g.reg_rt.count() else np.nan,
                win_pct=100*g.rewarded[g.responded].mean(), miss_pct=100*g.miss.mean(),
                late_pct=100*g.third.eq(2).mean(), left_pct=100*g.side[g.responded].eq(0).mean(),
                prior_win=g.prior_reward[g.prior_response].mean(), won5=g.won5.mean(), miss5=g.miss5.mean(),
                foreperiod=g.foreperiod.mean(), delay=g.delay.mean())


def expand(t, original, pair, name):
    selected = original['used_'+name].copy()
    assert selected.dtype == bool
    mate = pd.Series(-1, index=t.index)
    if pair:
        i = np.flatnonzero(selected)
        j = original.loc[selected, pair+'_other_trial'].to_numpy(int)
        assert (j >= 0).all() and len(set([*i, *j])) == len(i)*2
        assert np.all(i//20 == j//20) and np.all(t.side.values[i] == t.side.values[j])
        mate.iloc[i], mate.iloc[j] = j, i
        selected.iloc[j] = True
    return selected, mate


def plot(root, names, table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    plt.rcParams.update({'font.family': 'Segoe UI' if 'Segoe UI' in {
        f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans', 'font.size': 10})
    pivot = table.pivot(index='day', columns='test', values='n')[names]
    total = table.pivot(index='day', columns='test', values='total')[names]
    pct = 100*pivot/total
    fig, ax = plt.subplots(figsize=(12, 5.5), layout='constrained')
    im = ax.imshow(pct, cmap='Blues', aspect='auto', vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(pivot.to_numpy()):
        ax.text(j,i, f'{v}' if v else '—', color='white' if pct.iloc[i,j] > 57 else '#233646',
                ha='center', va='center')
    ax.set_yticks(range(len(pivot)), [f'{day}  ({n})' for day,n in zip(pivot.index, total.iloc[:,0])])
    labels = ['First lick', 'Past side', 'Recovery', 'Stopping', 'Response', 'Quiet cue', 'Latency', 'Lick match']
    ax.set_xticks(range(len(names)), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(im, ax=ax, label='Trials retained (%)')
    with (root/'selection.png').open('xb') as f:
        fig.savefig(f, dpi=170, format='png')
    plt.close(fig)
    with Image.open(root/'selection.png') as im:
        im.verify()


def audit_empty(t, path, root):
    """Reconstruct medians and matched estimates without pandas aggregation."""
    from statistics import median
    import warnings

    bins, empties, totals = [], [], []
    for name in ['third', 'five_min', 'run', 'schedule', 'all']:
        table = read(path, name)
        assert table.n.sum() == 5196 and table.rt_n.sum() == 4793 and table.choices.sum() == 4795
        for row in table.itertuples():
            if name == 'schedule':
                g = t[t.pL.eq(row.pL) & t.pR.eq(row.pR)]
            elif name == 'all':
                g = t
            else:
                g = t[(t.session == row.session) & (t[name] == row.interval)]
            x = list(g.reg_rt.dropna())
            assert (len(g), len(x), g.responded.sum(), g.miss.sum()) == (
                row.n, row.rt_n, row.choices, row.misses)
            if x:
                assert abs(1000*median(x)-row.median_ms) < 1e-6
            else:
                assert np.isnan(row.median_ms)
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter('always')
                    assert np.isnan(g.reg_rt.median())
                msgs = [str(w.message) for w in seen]
                empties.append(dict(table=name, day=g.day.iloc[0], interval=row.interval,
                                    first_min=g.minutes.min(), last_min=g.minutes.max(), n=len(g),
                                    choices=row.choices, misses=row.misses, rt_n=row.rt_n,
                                    missing=np.isnan(row.median_ms), message=' | '.join(msgs),
                                    warnings=msgs.count('Mean of empty slice')))
        bins.append(dict(table=name, bins=len(table), n=table.n.sum(), choices=table.choices.sum(),
                         valid_rt=table.rt_n.sum(), empty=table.median_ms.isna().sum()))
    observed = (path.parent.parent/'run.log').read_text().count('RuntimeWarning: Mean of empty slice')
    assert observed == sum(d['warnings'] for d in empties)
    save(root, 'empty_bins', empties)
    save(root, 'denominators', bins)
    matched = read(path, 'matched')
    changes = read(path, 'changes').set_index('session')
    models = read(path, 'slopes')
    for session, g in t.groupby('session'):
        verified = []
        for l, r in set(zip(g.pL, g.pR)):
            h = g[g.pL.eq(l) & g.pR.eq(r)]
            a, b = [h[h.third.eq(k)] for k in (0,2)]
            left, right = [list(v.reg_rt.dropna()) for v in (a,b)]
            if min(len(left),len(right)) < 5:
                continue
            weight = min(len(a),len(b))
            ms = 1000*(median(right)-median(left))
            miss = 100*(sum(b.miss)/len(b)-sum(a.miss)/len(a))
            row = matched[matched.session.eq(session) & matched.pL.eq(l) & matched.pR.eq(r)]
            assert len(row) == 1
            np.testing.assert_allclose(row.iloc[0][['weight','ms','miss_pp']].values.astype(float),
                                       [weight,ms,miss], atol=1e-7)
            verified.append([weight, weight*ms, weight*miss])
        w, x, y = np.sum(verified, axis=0)
        assert len(verified) == len(matched[matched.session == session])
        np.testing.assert_allclose(changes.loc[session, ['weight','ms','miss_pp']].values.astype(float),
                                   [w, x/w, y/w], atol=1e-7)
        ok = g.valid & ~g.auto & g.valid.shift(1, fill_value=False)
        for lag in range(2,6):
            ok &= g.valid.shift(lag, fill_value=False)
        for outcome in ['miss_pp', 'log_ms']:
            n = int(ok.sum() if outcome == 'miss_pp' else (ok & g.reg_rt.gt(0)).sum())
            counts = models.loc[(models.session == session) & (models.outcome == outcome), 'n']
            assert len(counts) == 3 and (counts == n).all()
        totals.append(dict(session=session, cells=len(verified), weight=w, ms=x/w, miss_pp=y/w,
                           miss_rows=ok.sum(), latency_rows=n))
    save(root, 'reconciled', totals)
    print('Empty summary cells', empties, 'original warnings', observed, flush=True)


def verify(args, root, guard):
    paths = get_inputs(args.jobs)
    assert set(paths) == {'behavior', *(row[0] for row in ENDPOINTS)}
    t = read(paths['behavior'])
    assert len(t) == 5196 and not t.duplicated(KEY).any()
    bounds = {Path(r['file']).stem: r['bounds'] for r in json.loads(
        (paths['behavior']/'sources.json').read_text())}
    audit_empty(t, paths['behavior'], root)
    sources = [dict(task=task, job=p.parents[1].name, sha256=digest(p/'trials.csv')) for task,p in paths.items()]
    save(root, 'input_tables', sources)
    flags, waterfall, failures, sessions, pairs, targets, summary, profiles = [], [], [], [], [], [], [], []
    names = []
    for task, name, region, pair, metric in ENDPOINTS:
        guard(root,args.reserve)
        column = 'first_lick' if name == 'choice' else name
        assert column not in t
        names.append(column)
        p = paths[task]
        data = read(p)
        pd.testing.assert_frame_equal(data[KEY], t[KEY], check_dtype=False)
        np.testing.assert_array_equal(data[['responded','rewarded','valid','side']], t[['responded','rewarded','valid','side']])
        records = read(p, 'recordings')
        records = records[(records.test == name) & (records.group == region) & records[metric].notna()]
        audit = read(p, 'eligibility').query("test == @name").set_index('session')
        assert len(audit) == 11 and records.session.is_unique
        t[column] = False
        if pair:
            t[name+'_anchor'] = False
            t[name+'_mate'] = -1
        for session, group in t.groupby('session'):
            row = dict(test=name, session=session, mouse=group.mouse.iloc[0], day=group.day.iloc[0])
            orig = data.loc[group.index].reset_index(drop=True)
            g = group.reset_index(drop=True)
            np.testing.assert_array_equal(g.stored_trial_index, np.arange(len(g)))
            used, partner = expand(g, orig, pair, name)
            assert used.sum() == audit.loc[session, 'trials']*(2 if pair else 1)
            f = expected_flags(g, name, orig, bounds[session])
            if not (f.all(axis=1) | ~used).all():
                print('Gate disagreement', row, f.loc[used].all(), flush=True)
                raise ValueError('Selected rows contradict prerequisites')
            if not pair:
                np.testing.assert_array_equal(f.all(axis=1), used)
            else:
                f['matched_both_members'] = used
            if name == 'prior':
                f['split_interior'] = g.stored_trial_index.mod(20).ge(2)
            f['estimated'] = audit.loc[session,'status'] != 'insufficient'
            f['regional_metric'] = session in set(records.session)
            retained = f.all(axis=1)
            t.loc[group.index,column] = retained.to_numpy()
            if pair:
                t.loc[group.index,name+'_mate'] = partner.values
                t.loc[group.index,name+'_anchor'] = orig['used_'+name].values
            prior = pd.Series(True,index=g.index)
            for rule, passed in f.items():
                waterfall.append(dict(**row, rule=rule, total=len(g), individual=(~passed).sum(),
                                      additional=(prior & ~passed).sum(), remaining=(prior & passed).sum()))
                prior &= passed
            patterns = (~f).apply(lambda v: '|'.join(f.columns[v]) or 'included', axis=1)
            for why, n in patterns.value_counts().items():
                failures.append(dict(**row, pattern=why, trials=n))
            flags.append(pd.concat([g[KEY], f, pd.DataFrame(dict(test=name, nominal=used,
                                retained=retained, partner=partner, failure=patterns))],axis=1))
            sessions.append(dict(**row,total=len(g), nominal=used.sum(), status=audit.loc[session,'status'],
                                 contributes=retained.any(), **{k:v for k,v in numbers(g[retained]).items()
                                                                if k not in ('mice','recordings')}))
            for tag, keep in [('included',retained), ('excluded',~retained)]:
                profiles.append(dict(**row, subset=tag, **numbers(g[keep])))
        g = t[t[column]]
        assert g.session.nunique() == len(records)
        summary.append(dict(test=name, group=region, metric=metric, **numbers(g)))
        for mouse,h in t.groupby('mouse'):
            targets.append(dict(test=name, mouse=mouse, total=len(h), **numbers(h[h[column]])))
        for tag, keep in [('included', t[column]), ('excluded', ~t[column]),
                          ('other_same_recordings', ~t[column] & t.session.isin(g.session))]:
            profiles.append(dict(test=name,mouse='all',session='all',day='all',subset=tag,**numbers(t[keep])))
    save(root, 'flags', pd.concat(flags,ignore_index=True))
    save(root, 'rules', waterfall)
    save(root, 'overlapping_failures', failures)
    by_rec = save(root, 'by_recording', sessions)
    save(root, 'by_mouse', targets)
    save(root, 'profiles', profiles)
    save(root, 'totals', summary)
    save(root, 'trials', t)
    plot(root,names,by_rec.replace({'test': {'choice':'first_lick'}}))
    support, both, groups = [], [], []
    for a, b in combinations(names, 2):
        common = t[a] & t[b]
        overlap = t[common]
        pairs.append(dict(a=a, b=b, union=(t[a]|t[b]).sum(), **numbers(overlap)))
        for day, g in t.groupby('day'):
            both.append(dict(day=day, mouse=g.mouse.iloc[0], a=a, b=b, first=g[a].sum(), second=g[b].sum(),
                             common=(g[a] & g[b]).sum(), misses=(g[a] & g[b] & g.miss).sum()))
        for one, other in [(a,b),(b,a)]:
            h = t[t[one] & t.session.isin(t.loc[t[other],'session'])]
            for tag, frame in [('same_recordings',h),('shared_ids',overlap)]:
                groups.append(dict(test=one, other=other, subset=tag, **numbers(frame)))
            if one not in ('base','motor','stop_change'):
                continue
            v = []
            for session,g in h.groupby('session'):
                part = g.set_index('stored_trial_index')
                anchors = part[part[one+'_anchor'].eq(True)]
                mates = part.loc[anchors[one+'_mate'].astype(int)]
                complete = anchors[other].to_numpy() & mates[other].to_numpy()
                v.append(dict(test=one, other=other, session=session, mouse=g.mouse.iloc[0],
                              pairs=len(anchors), intact=complete.sum(), one_member=(
                                  anchors[other].to_numpy() != mates[other].to_numpy()).sum()))
            if v:
                support.extend(v)
    save(root, 'overlap', pairs)
    save(root, 'shared_profiles', groups)
    save(root, 'shared_by_recording', both)
    sp = save(root, 'pair_support', support)
    save(root, 'pair_counts', sp.groupby(['test','other'])[['pairs','intact','one_member']].sum().reset_index())
    print('Eight saved masks and supported trial counts verified', flush=True)
