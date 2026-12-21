"""Read-only verification of completed Penn runs, with direct primary spike contrasts."""
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image

from src.data.io import ACTIVE_H5_ROOT
from src.data.recording import Recording
from .checks import check_reference
from .observations import Session


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(directory, name):
    return pd.read_csv(directory/(name+'.csv'), dtype={'mouse': str})


def write(df, directory, name):
    df.to_csv(directory/(name+'.csv'), index=False, mode='x', float_format='%.10g')


def count(spikes, when, a, b):
    """Independent direct count on source times in half-open windows."""
    return np.array([[(bisect_left(train, t+b)-bisect_left(train, t+a))/(b-a)
                      for t in when] for train in spikes]).T


def slope(y, x, columns):
    matrix = np.column_stack([np.ones(len(x)), x, *columns])
    return np.linalg.lstsq(matrix, y, rcond=1e-9)[0][1]


TARGETS = dict(timing='choice', history='prior', consumption='recovery', cue='engagement',
               stopping='stop_change', preparation='same_change', regional='base', transfer='base')


def closest(licks, estimate):
    # Stored event times are rounded in CSV. Resolve to full precision on the event clock.
    times = np.array([licks[np.argmin(abs(licks-x))] for x in estimate])
    np.testing.assert_allclose(times, estimate, atol=.000006, rtol=0)
    return times


def recalculate(task, s, trial, mask):
    t = s.t

    def hz(event, a, b):
        return count(s.spikes, np.asarray(event)[mask], a, b)

    def fit(y, x, cols):
        return slope(y, np.asarray(x, float)[mask], [np.asarray(c, float)[mask] for c in cols])

    def delta(event):
        return count(s.spikes, event, .05, .25)-count(s.spikes, event, -.25, -.05)

    if task == 'timing':
        assert t.isolated[mask].all() and t.prior_valid[mask].all()
        cols = [t.ipsi, t.rewarded, t.ipsi*t.rewarded, np.log1p(t.rt), np.log1p(t.duration),
                np.log1p(t['count']), t.pL, t.pR, t.prior_ipsi, t.prior_reward, t.prior_response]
        if s.speed is not None:
            cols.append(np.log1p(t.choice_speed))
        return fit(hz(t.choice, 0., .2)-hz(t.choice, -.2, 0.), t.late, cols)
    if task == 'history':
        assert (t.responded & t.valid & t.prior_response)[mask].all()
        two = (t.valid & t.responded).shift(2, fill_value=False)
        ipsi = s.sides[s.ipsi]
        licks = [bisect_left(ipsi, c)-bisect_left(ipsi, c-.5) for c in t.cue]
        cols = [t.ipsi, t.prior_reward, t.pL, t.pR, t.pL.shift(), t.pR.shift(), np.log1p(t.since_choice),
                t.elapsed, t.elapsed**2, t.ipsi.shift(2).where(two, .5), t.rewarded.shift(2).where(two, 0.),
                two, np.log1p(t.precue_licks), np.log1p(licks)]
        if s.speed is not None:
            cols.append(np.log1p(t.precue_speed))
        return fit(hz(t.cue, -.5, 0.), t.prior_ipsi, cols)
    if task == 'consumption':
        mid = closest(s.licks, trial.mid[mask])
        assert t.rewarded[mask].eq(1).all() and t.isolated[mask].all()
        assert np.all(mid-t.onset[mask] >= .5) and np.all(t.offset[mask]-mid >= .5)
        return (delta(t.offset.to_numpy()[mask])-delta(mid)).mean(0)
    if task == 'cue':
        assert t.early_licks[mask].eq(0).all()
        cols = [t.prior_response, t.prior_ipsi, t.prior_reward,
                sum(t.responded.astype(float).shift(k) for k in range(1, 6))/5,
                sum((t.responded & t.rewarded.eq(1)).astype(float).shift(k) for k in range(1, 6))/5,
                t.pL, t.pR, t.elapsed, t.elapsed**2]
        if s.speed is not None:
            cols.append(np.log1p(t.cue_speed))
        return fit(hz(t.cue, 0., .1)-hz(t.cue, -.2, 0.), t.responded, cols)
    key = dict(preparation='same', stopping='stop').get(task, 'base')
    index = pd.Index(t.stored_trial_index)
    j = index.get_indexer(trial[key+'_other_trial'][mask])
    assert (j >= 0).all()
    np.testing.assert_array_equal(t.side.to_numpy()[mask], t.side.to_numpy()[j])
    if task == 'stopping':
        a = closest(s.licks, trial.stop_event[mask])
        b = closest(s.licks, trial.stop_event.to_numpy()[j])
        assert np.all(a == t.offset.to_numpy()[mask])
        assert np.all(t.offset.to_numpy()[j] >= b+.25-1e-10)
        return (delta(a)-delta(b)).mean(0)
    assert (t.rt[mask].ge(.1) & t.rt[mask].lt(.2)).all() and np.all(t.rt.to_numpy()[j] >= .2)

    def response(event):
        return count(s.spikes, event, 0., .1)-count(s.spikes, event, -.2, 0.)
    return (response(t.cue.to_numpy()[mask])-response(t.cue.to_numpy()[j])).mean(0)


def paired_audit(t, block):
    assignments = 0
    for name in t.columns:
        if not name.endswith('_other_trial'):
            continue
        for _, rows in t.groupby('session'):
            ok = rows[name].ge(0)
            a = rows.stored_trial_index[ok].to_numpy()
            b = rows[name][ok].to_numpy()
            np.testing.assert_array_equal(a//block, b//block)
            assert set(b).issubset(set(rows.stored_trial_index))
            assert len(np.unique(np.r_[a, b])) == 2*len(a)
            assignments += len(a)
    return assignments


def levels(root):
    group = ['test', 'group', 'metric']
    rec = read_csv(root, 'recordings')
    summary = read_csv(root, 'summary').set_index(group)
    mice = read_csv(root, 'mice').set_index(group+['mouse'])
    assert summary.index.is_unique and mice.index.is_unique
    assert not rec.duplicated(['test', 'group', 'session']).any()
    long = rec.melt(id_vars=['test', 'group', 'mouse'], value_vars=summary.index.get_level_values(
        'metric').unique().tolist(), var_name='metric').dropna(subset=['value'])
    by_mouse = long.groupby(group+['mouse']).value.agg(['mean', 'size'])
    by_study = mice.groupby(level=group).effect.agg(['mean', 'size'])
    for actual, size, calculated in [(mice, 'sessions', by_mouse), (summary, 'mice', by_study)]:
        assert set(actual.index) == set(calculated.index)
        calculated = calculated.reindex(actual.index)
        np.testing.assert_allclose(actual.effect, calculated['mean'], atol=2e-5, rtol=1e-6)
        np.testing.assert_array_equal(actual[size], calculated['size'])
    return len(rec), len(mice), len(summary)


def check_alignment(directory, trials):
    rows = read_csv(directory, 'scores')
    rec = read_csv(directory, 'recordings')
    for (session, group, parity), subset in rows.groupby(['session', 'group', 'test_parity']):
        t = trials[trials.session == session].set_index('stored_trial_index')
        left, right = t.loc[subset.fast_id], t.loc[subset.slow_id]
        assert len(set(subset.fast_id) | set(subset.slow_id)) == 2*len(subset)
        assert np.all((left.index//20) % 2 == parity)
        np.testing.assert_array_equal(left.index//20, right.index//20)
        np.testing.assert_array_equal(left.side, right.side)
        assert left.rt.le(.2).all() and right.rt.ge(.2).all()
        name = 'clock' if parity == 1 else 'swap_clock'
        saved = rec[(rec.session == session) & (rec.group == group) & (rec.test == name)]
        assert len(saved) == 1
        np.testing.assert_allclose(saved.signed_error_hz2.iloc[0],
                                   (subset.lick_gain-subset.cue_gain).mean(), atol=2e-5)


def compare_slope(s, task, inputs, output):
    name = TARGETS[task]
    trials, coefficients, audit = inputs
    t = trials[trials.session.eq(s.name)].reset_index(drop=True)
    np.testing.assert_array_equal(t.stored_trial_index, s.t.stored_trial_index)
    np.testing.assert_array_equal(t.valid, s.t.valid)
    np.testing.assert_allclose(t.cue, s.t.cue, atol=.000006, rtol=0)
    target = coefficients[coefficients.test.eq(name)].set_index('global_unit_id')
    target = target.reindex(s.units.global_unit_id)
    result = audit.loc[(audit.test == name) & (audit.session == s.name)].iloc[0]
    mask = t['used_'+name].to_numpy(bool)
    assert mask.sum() == result.trials
    if result.status == 'insufficient':
        assert target.effect.isna().all()
        return
    assert target.effect.notna().all()
    data = dict(task=task, test=name, session=s.name, mouse=s.mouse, trials=int(mask.sum()),
                nonresponses=int((mask & ~s.t.responded).sum()), units=len(s.units),
                cp=s.units.region.eq('CP').sum(), acb=s.units.region.eq('ACB').sum())
    parts = [('effect', mask)]
    if task == 'history' and result.status == 'split':
        rows = t.stored_trial_index.to_numpy()
        parts.extend((key, mask & (rows % 20 >= 2) & ((rows//20) % 2 == i))
                     for i, key in enumerate(['even', 'odd']))
    for key, use in parts:
        est = recalculate(task, s, t, use)
        np.testing.assert_allclose(est, target[key], atol=1e-6, rtol=1e-6)
        output.append(dict(**data, estimate=key, fit_n=use.sum(), max_error=abs(est-target[key]).max()))


def persistence(lags, units, root):
    assert sorted(lags) == [.35, .5, .7]
    z = units.set_index('global_unit_id')[['mouse', 'session', 'label', 'sorting', 'region']].copy()
    med = units.groupby('session').drift_ptp.transform('median')
    z['stable'] = (units.drift_ptp.le(med) & units.rate_change.le(.5)).to_numpy()
    fields = []
    for gap, frame in sorted(lags.items()):
        field = 'direction_'+str(gap)
        fields.append(field)
        x = frame[frame.test == 'first_lag'].set_index('global_unit_id')
        z[field] = x.reversal_fraction*np.sign(x.late_a)
    z['common_support'] = z[fields].notna().all(axis=1)
    z['persistent'] = (z[fields].eq(1).all(axis=1) | z[fields].eq(-1).all(axis=1))
    write(z.reset_index(), root, 'reversal_ids')
    write(z[z.common_support].groupby(['mouse', 'stable']).persistent.agg(['size', 'sum']).reset_index(),
          root, 'reversal_by_mouse')
    print('Common support, persistent same direction, stable persistent',
          int(z.common_support.sum()), int(z.persistent.sum()), int((z.stable & z.persistent).sum()))


def influence(units, data, root):
    from scipy.stats import trim_mean
    coef = data['regional'][1].query("test == 'base'")
    rows = []
    for (mouse, session), u in coef.merge(units, on='global_unit_id').groupby(['mouse', 'session']):
        a, c = [u.effect[u.region == k].to_numpy() for k in ['ACB', 'CP']]
        if min(len(a), len(c)) < 3:
            continue
        leave = np.r_[(a.sum()-a)/(len(a)-1)-c.mean(), a.mean()-(c.sum()-c)/(len(c)-1)]
        rows.append(dict(mouse=mouse, session=session, acb=a.mean(), cp=c.mean(),
                         effect=a.mean()-c.mean(), trimmed=trim_mean(a, .1)-trim_mean(c, .1),
                         medians=np.median(a)-np.median(c), drop_min=leave.min(), drop_max=leave.max()))
    rec = pd.DataFrame(rows)
    assert len(rec) == 9
    means = rec.groupby('mouse').mean(numeric_only=True)
    overall = means.mean()
    weight = 1/(len(means)*rec.groupby('mouse').effect.transform('size'))
    rec['overall_drop_one_recording'] = [rec.drop(i).groupby('mouse').effect.mean().mean() for i in rec.index]
    for col in ['drop_min', 'drop_max']:
        rec['overall_'+col] = overall.effect + (rec[col]-rec.effect)*weight
    write(rec, root, 'influence')
    means.loc['overall'] = overall
    write(means[['acb', 'cp', 'effect', 'trimmed', 'medians']].reset_index(), root, 'robust')
    print('Omit any unit', rec.overall_drop_min.min(), rec.overall_drop_max.max())
    print('Omit any recording', rec.overall_drop_one_recording.min(), rec.overall_drop_one_recording.max())


def verify(args, root, disk_guard):
    jobs = args.jobs or []
    assert len(jobs) == len(set(jobs)) and all(re.fullmatch('[0-9a-f]{32}', j) for j in jobs)
    run_root = Path('/home/jposchl/eden-runs/allen_striatum')
    ledger, data, lags = [], {}, {}
    units, metadata, reference = [], [], None
    for job in jobs:
        directory = run_root/job/'output/foraging'
        print('Reading', job, flush=True)
        settings = json.loads((directory/'settings.json').read_text())
        assert settings['job'] == job and settings['inputs'] == str(ACTIVE_H5_ROOT)
        assert settings['block'] in (20, 40) and settings['seed'] == 20261221
        task = settings['task']
        u, t = [read_csv(directory, key) for key in ('units', 'trials')]
        assert len(u) == 856 and len(t) == 5196 and u.global_unit_id.is_unique
        assert not t.duplicated(['session', 'stored_trial_index']).any()
        diff = ['global_unit_id', 'session', 'mouse', 'sorting', 'label', 'region', 'hemisphere']
        src = json.loads((directory/'sources.json').read_text())
        core = [{k: item[k] for k in ['file', 'identity', 'modified_ns', 'bytes']} for item in src]
        info = json.loads((directory/'reference_sha256.json').read_text())
        if reference is None:
            reference = u[diff], core, info
        pd.testing.assert_frame_equal(reference[0], u[diff])
        assert reference[1] == core and reference[2] == info
        png = directory/'mouse_effects.png'
        if png.exists():
            with Image.open(png) as image:
                image.verify()
        rec, mice, summaries = levels(directory)
        if task == 'alignment':
            check_alignment(directory, t)
        if task == 'laterality':
            table = read_csv(directory, 'recordings')
            paired = table[table.test.isin(['omitted', 'rewarded']) & table.group.eq('all')]
            sides = u[['session', 'hemisphere']].drop_duplicates()
            write(paired.merge(sides, on='session', validate='many_to_one'), root, 'laterality_support')
        if task in TARGETS:
            assert task not in data and settings['gap'] == .5
            data[task] = (t, read_csv(directory, 'coefficients'), read_csv(directory, 'eligibility'))
        elif task == 'latency':
            lags[settings['gap']] = read_csv(directory, 'lags')
        ledger.append(dict(job=job, task=task, gap=settings['gap'], block=settings['block'], png=png.exists(),
                           recordings=rec, mice=mice, summaries=summaries,
                           assignments=paired_audit(t, settings['block']),
                           summary_sha256=digest(directory/'summary.csv')))
    assert set(data) == set(TARGETS)
    for name in ['preparation', 'regional', 'transfer']:
        key = 'same' if name == 'preparation' else 'base'
        np.testing.assert_array_equal(data['regional'][0].base_other_trial, data[name][0][key+'_other_trial'])
    ledger = pd.DataFrame(ledger)
    write(ledger, root, 'ledger')
    print('Checked', ledger[['png', 'recordings', 'mice', 'summaries', 'assignments']].sum().to_dict())
    checked, coverage = [], []
    for path in sorted(ACTIVE_H5_ROOT.glob('*.h5')):
        print('Independent counts', path.name, flush=True)
        disk_guard(root, args.reserve)
        with Recording(path) as rec:
            s = Session(rec, .5)
            metadata.append(s.meta)
            units.append(s.units.assign(session=s.name, mouse=s.mouse))
            coverage.append(dict(mouse=s.mouse, session=s.name, trials=len(s.t), valid=int(s.t.valid.sum()),
                                 choices=int(s.t.responded.sum()), speed=int(s.speed is not None),
                                 misses=int((~s.t.responded).sum()),
                                 valid_misses=int((~s.t.responded & s.t.valid).sum()),
                                 with_contacts=s.meta['nonresponse_with_contacts']))
            for task, inputs in data.items():
                compare_slope(s, task, inputs, checked)
    units = pd.concat(units, ignore_index=True)
    assert reference[2] == check_reference(units, metadata)
    assert reference[1] == [{k: row[k] for k in ['file', 'identity', 'modified_ns', 'bytes']}
                            for row in metadata]
    pd.testing.assert_frame_equal(reference[0], units[reference[0].columns], check_dtype=False)
    coverage = pd.DataFrame(coverage)
    write(coverage, root, 'coverage')
    coverage['sessions'] = 1
    write(coverage.groupby('mouse').sum(numeric_only=True).reset_index(), root, 'behavior')
    for name, keys in [('cohort', ['mouse', 'session', 'hemisphere', 'region', 'label', 'sorting']),
                       ('balance', ['mouse', 'region', 'label'])]:
        counts = units.assign(sua=units.sorting.eq('sua')).groupby(keys).sua.agg(['size', 'sum'])
        write(counts.rename(columns={'size': 'units', 'sum': 'sua'}).reset_index(), root, name)
    checked = pd.DataFrame(checked)
    write(checked, root, 'reconstructed')
    stats = checked.groupby(['task', 'estimate']).agg(
        sessions=('session', 'size'), mice=('mouse', 'nunique'), rows=('fit_n', 'sum'),
        units=('units', 'sum'), max_error=('max_error', 'max'))
    write(stats.reset_index(), root, 'validation')
    persistence(lags, units, root)
    influence(units, data, root)
    print('Validation passed', flush=True)
