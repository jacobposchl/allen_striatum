"""Characterize prespecified and selected cases. No inference on selected units."""
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .timing import balance

HIST = Path('/home/jposchl/allen_striatum/results/experiments/neuron_tuning_profile')
RUNS = Path('/home/jposchl/eden-runs/allen_striatum')
DATES = {'745502_2024-12-10': [159, 136, 132, 386],
         '745502_2024-12-11': [167], '754313_2025-04-09': [127], '754313_2025-03-31': []}
NAMES = ['left_omission', 'left_reward', 'right_omission', 'right_reward']


def setup(tests, jobs):
    import json
    assert len(set(jobs)) == len(jobs) == 3
    seen = []
    for j in jobs:
        assert re.fullmatch('[a-f0-9]{32}', j)
        folder = RUNS/j/'output/foraging'
        cfg = json.loads((folder/'settings.json').read_text())
        assert cfg['job'] == j and cfg['task'] == 'latency'
        cols = ['session', 'stored_trial_index', 'lag_fold']
        used = pd.read_csv(folder/'trials.csv', usecols=cols)
        seen.append(used.assign(gap=cfg['gap']))
    tests.seen = pd.concat(seen)
    assert sorted(tests.seen.gap.unique()) == [.35, .5, .7]


def read(tests, date, name):
    path = HIST/date/'lick_timing_clusters_5min'/(name+'.csv')
    tests.extra.setdefault('historical_inputs', []).append(pd.DataFrame([dict(
        source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())]))
    return pd.read_csv(path)


def old_members(s, tests, date):
    u = s.units
    if date not in ['745502_2024-12-10', '754313_2025-03-31']:
        return DATES[date]
    units = read(tests, date, 'units')
    if date == '745502_2024-12-10':
        ids = DATES[date]
        changes = read(tests, date, 'unit_timing_changes')
        tests.extra['prior_lags'] = [changes[changes.unit_id.isin(ids)]]
    else:
        members = read(tests, date, 'cluster_membership')
        ids = members.query("condition == 'right_omission' and cluster == 2").unit_id.tolist()
        assert len(set(ids)) == len(ids) == 21
        w = read(tests, date, 'unit_window_timing')
        support = read(tests, date, 'window_support')
        w = w[w.condition.eq('right_omission') & w.unit_id.isin(ids)]
        lag = w.pivot(index='center_min', columns='unit_id', values='peak_lag_s')
        valid = w.pivot(index='center_min', columns='unit_id', values='eligible')
        lag = lag.where(valid)
        info = support[support.condition.eq('right_omission')].set_index('center_min').copy()
        info['contributing'] = lag.count(axis=1)
        info['median_s'] = lag.median(axis=1).where(info.contributing >= 3)
        info['current'] = lag.loc[:, lag.columns.intersection(u.id)].count(axis=1)
        x = info.median_s.dropna()
        np.testing.assert_allclose([x.iloc[:3].median(), x.iloc[-3:].median()], [-.7, .6])
        tests.extra['historical_windows'] = [info.reset_index()]
        rows = []
        # Approximate the original window support by interval intersection; keep both
        # historical counts and distinct trial IDs. The source used 50 ms bin centers.
        trial = s.t[s.t.usable & s.t.side.eq(1) & s.t.rewarded.eq(0)]
        for k, window in enumerate(x.index):
            valid = (trial.cue < window*60+150) & (trial.stop_time > window*60-150)
            for i in trial.stored_trial_index[valid]:
                rows.append(dict(center=window, stored_trial_index=i, first=k < 3, last=k >= len(x)-3))
        frame = pd.DataFrame(rows)
        tests.extra['historical_trials'] = [frame]
        first = set(frame[frame['first']].stored_trial_index)
        last = set(frame[frame['last']].stored_trial_index)
        paired = (lag[lag.index <= 30].count() >= 2) & (lag[lag.index >= 45].count() >= 2)
        a, b = lag.loc[x.index[:3]], lag.loc[x.index[-3:]]
        common = (a.count() >= 2) & (b.count() >= 2)
        tests.extra['historical_support'] = [pd.DataFrame([dict(
            cluster=len(ids), current=len(set(ids) & set(u.id)), windows=len(x),
            shared_windows=len(set(a.index) & set(b.index)), clock_paired=paired.sum(),
            paired_ends=common.sum(), first_trials=len(first), last_trials=len(last),
            shared_trials=len(first & last), max_window=info.index.max(),
            first_lag=x.iloc[:3].median(), last_lag=x.iloc[-3:].median())])]
    common = sorted(set(ids) & set(u.id))
    np.testing.assert_array_equal(units.set_index('id').loc[common].global_unit_id,
                                  u.set_index('id').loc[common].global_unit_id)
    return common


def detail(s, tests, ids, match, name, measures):
    t = s.t
    e, l = [np.flatnonzero((match >= 0) & t.late.eq(k)) for k in (0, 1)]
    e, l = [a[np.argsort(match[a])] for a in [e, l]]
    assert len(e) == len(l) and (match[e] == match[l]).all()
    np.testing.assert_array_equal(t.physical.to_numpy()[e], t.physical.to_numpy()[l])
    rows = []
    for condition in ['pooled']+NAMES:
        use = np.ones(len(e), bool) if condition == 'pooled' else t.physical.iloc[e].eq(condition).to_numpy()
        for unit in s.units[s.units.id.isin(ids)].itertuples():
            row = dict(session=s.name, mouse=s.mouse, unit=unit.id, sorting=unit.sorting, label=unit.label,
                       region=unit.region, drift=unit.drift_ptp, median_drift=s.units.drift_ptp.median(),
                       hz1=unit.early_hz, hz2=unit.late_hz, comparison=name, condition=condition,
                       pairs=int(use.sum()), supported=bool(use.sum() >= 10))
            for k, ix in enumerate([e[use], l[use]], start=1):
                row[f'blocks{k}'] = len(np.unique(tests.b[ix]))
                if len(ix):
                    for key, values in measures.items():
                        row[f'{key}{k}'] = values[ix, unit.Index].mean()
                    for key in ['rt', 'count', 'duration', 'choice_speed']:
                        row[f'{key}{k}'] = t[key].iloc[ix].mean()
            rows.append(row)
    if rows:
        frame = pd.DataFrame(rows)
        tests.extra.setdefault('examples', []).append(frame)
        if not s.name.startswith('754313_2025-03-31'):
            cols = ['unit', 'comparison', 'condition', 'pairs', 'blocks1', 'blocks2', 'change1', 'change2',
                    'pre1', 'post1', 'pre2', 'post2', 'last1', 'last2', 'earlier1', 'earlier2']
            tests.extra.setdefault('cases', []).append(frame.reindex(columns=cols))
        elif name == 'all':
            focus = frame[frame.condition.eq('right_omission')]
            tests.extra['march'] = [focus.mean(numeric_only=True).to_frame().T.assign(units=len(focus))]


def run(s, tests):
    t = s.t
    speed = s.speed is not None
    t['physical'] = [NAMES[int(2*a+b)] if ok else 'other'
                     for a, b, ok in zip(t.side, t.rewarded, t.valid & t.responded)]
    keep = t.isolated & s.support(t.cue-.6, t.offset+.5) & t.cue.sub(.6).ge(t.start_time)
    if speed:
        keep &= t.choice_speed.notna()
    both = balance(t, keep, speed)
    t['matched'] = both
    pre = s.hz(t.choice, -.2, 0.)
    post = s.hz(t.choice, 0., .2)
    measures = dict(pre=pre, post=post, change=post-pre,
                    last=s.hz(t.offset, 0, .2)-s.hz(t.offset, -.2, 0),
                    earlier=s.hz(t.cue, -.2, 0)-s.hz(t.cue, -.4, -.2))
    tests.test('matched', post-pre, both >= 0, t.late)
    for cond in NAMES:
        subset = (both >= 0) & t.physical.eq(cond)
        tests.balance.append(dict(session=s.name, condition=cond, early=(keep & t.physical.eq(cond)
                               & t.late.eq(0)).sum(), late=(keep & t.physical.eq(cond)
                               & t.late.eq(1)).sum(), pairs=subset.sum()//2))
        tests.test(cond, post-pre, subset, t.late)
        tests.test(cond+'_end', measures['last'], subset, t.late)
    date = s.name[:17]
    if date not in DATES:
        return
    ids = old_members(s, tests, date)
    detail(s, tests, ids, both, 'all', measures)
    selected = tests.seen[tests.seen.session.eq(s.name)]
    assert len(selected) == 3*len(t)
    already = set(selected[selected.lag_fold >= 0].stored_trial_index)
    t['lag_selected'] = t.stored_trial_index.isin(already)
    for key, valid in [('unused', ~t.lag_selected),
                       ('unused_blocks', ~np.isin(tests.b, tests.b[t.lag_selected]))]:
        match = balance(t, keep & valid, speed)
        t['matched_'+key] = match
        detail(s, tests, ids, match, key, measures)
