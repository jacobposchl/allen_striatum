"""Original trial, bisection and independent least-squares checks on the Dataset follow-ups."""
from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image

from src.data.io import ACTIVE_H5_ROOT
from src.data.recording import Recording
from .audit import count, digest, levels
from .behavior import save
from .contrasts import evaluate, mouse_p
from .eligibility import get_inputs, read
from .observations import Session


def membership(paths, t, root):
    flags = read(paths['eligibility'], 'flags')
    totals = read(paths['eligibility'], 'totals')
    keys = ['session','stored_trial_index','id']
    sets = {}
    for item in totals.itertuples():
        orig = flags[flags.test == item.test]
        assert len(orig) == len(t) and not orig.duplicated(keys).any()
        col = 'first_lick' if item.test == 'choice' else item.test
        retained = set(orig.loc[orig.retained,keys].itertuples(index=False,name=None))
        assert len(retained) == item.n
        assert retained == set(t.loc[t[col],keys].itertuples(index=False,name=None))
        sets[col] = retained
    shared = read(paths['eligibility'], 'overlap').set_index(['a','b'])
    assert len(shared) == 28
    for a,b in combinations(sets,2):
        assert len(sets[a] & sets[b]) == shared.loc[(a,b),'n']
    audit = []
    for task, filename in [('behavior','time_course.png'), ('eligibility','selection.png'),
                           ('context','mouse_effects.png'), ('local_cue','mouse_effects.png')]:
        path = paths[task]/filename
        with Image.open(path) as im:
            im.load()
            assert np.asarray(im).std() > 1
            audit.append(dict(task=task, file=filename, width=im.width,height=im.height,sha256=digest(path)))
    save(root,'images',audit)


def direct_support(s, source, pair, cue, data):
    n = len(s.t)
    assert len(source) == n
    raw = s.rec.trials
    name = s.name
    np.testing.assert_array_equal(raw.id,source.id)
    np.testing.assert_array_equal(raw.animal_response,source.side)
    np.testing.assert_array_equal(raw.reward_probabilityL,source.pL)
    np.testing.assert_array_equal(raw.reward_probabilityR,source.pR)
    delivery = raw.rewarded_historyL.eq(1) | raw.rewarded_historyR.eq(1)
    np.testing.assert_array_equal(delivery,source.won)
    np.testing.assert_array_equal(s.t.valid,source.valid)
    new = np.r_[True,np.any(np.diff(source[['pL','pR']].values,axis=0)!=0,axis=1)]
    runs = np.cumsum(new)
    np.testing.assert_array_equal(runs,source.run)
    previous = np.asarray([k>=5 and all(s.t.valid.iloc[k-5:k]) for k in range(n)])
    np.testing.assert_array_equal(previous,source.past_ok)
    # Reconstruct membership from the original saved estimates, independent of the joined table.
    p = data['regional'][0].loc[lambda d:d.session.eq(name)].reset_index(drop=True)
    q = data['cue'][0].loc[lambda d:d.session.eq(name)].reset_index(drop=True)
    original = p.used_base.to_numpy() & (name in data['regional'][1].index)
    slow = np.where(original,p.base_other_trial,np.arange(n)).astype(int)
    assert np.all(slow[original]>=0)
    both = original.copy()
    both[slow[original]] = True
    np.testing.assert_array_equal(both,source.base)
    primary = q.used_engagement.to_numpy() & (name in data['cue'][1].index)
    np.testing.assert_array_equal(primary,source.engagement)
    same = original & (runs==runs[slow])
    strict = same & previous & previous[slow]
    joint = original & primary & primary[slow]
    for col in ['restricted','adjusted','absolute_pre','absolute_post','earlier_change']:
        np.testing.assert_array_equal(strict,pair['used_'+col])
    np.testing.assert_array_equal(joint,pair.used_joint_pairs)
    with_speed = primary & (s.t.precue_speed.notna().values if s.speed is not None else True)
    cells = [tuple(x) for x in zip(np.arange(n)//20,runs)]
    retain = np.zeros(n,bool)
    y = source.responded.to_numpy()
    for cell in set(cells):
        ids = [i for i,v in enumerate(cells) if v == cell and with_speed[i]]
        if 2 <= y[ids].sum() < len(ids):
            retain[ids] = True
    for col in ['restricted','adjusted','absolute_pre','absolute_post','earlier_change']:
        np.testing.assert_array_equal(retain,cue['used_'+col])
    h = joint & with_speed & with_speed[slow]
    h[slow[h]] = True
    mixed = np.zeros(n,bool)
    for i in range(0,n,20):
        sl = slice(i,i+20)
        miss = with_speed[sl] & ~y[sl]
        if miss.any() and h[sl].any():
            mixed[sl] = h[sl] | miss
    np.testing.assert_array_equal(mixed,cue.used_joint_pairs)
    return slow, dict(rows=n,changes=new.sum()-1,original=original.sum(),same_run=same.sum(),
                      valid_history=strict.sum(),shared=joint.sum(),initial=primary.sum(),
                      choices=(retain & y).sum(),misses=(retain & ~y).sum(),strata=len({
                          cells[i] for i in np.flatnonzero(retain)}))


def design(s):
    raw, t = s.rec.trials, s.t
    delay = raw.goCue_start_time-raw.delay_start_time
    wait = raw.delay_start_time-raw.start_time
    won = t.responded & t.rewarded.eq(1)
    lag = lambda v: sum(v.astype(float).shift(j) for j in range(2,6))/4
    return np.column_stack([t.elapsed,np.log1p(wait),np.log1p(delay),t.prior_reward,t.prior_ipsi,
                            lag(won),lag(~t.responded)])


def direct_fit(s, task, name, saved, slow, rates):
    t = s.t
    i = np.flatnonzero(saved['used_'+name].values)
    z = design(s)
    if task == 'context':
        j = slow[i]
        y = {k: v[i]-v[j] for k,v in rates.items()}
        nuisance = z[i]-z[j]
        if name == 'running':
            speed = np.log1p(t.precue_speed.values)
            nuisance = np.column_stack([nuisance,speed[i]-speed[j]])
        if name in ('joint_pairs','restricted'):
            nuisance = np.empty((len(i),0))
        x = np.ones(len(i))
    else:
        y = {k: v[i] for k,v in rates.items()}
        x = t.responded.values[i].astype(float)
        # All stratum indicators, no global intercept, instead of reference coding.
        run = saved.run.values[i] if name != 'joint_pairs' else np.zeros(len(i))
        cell = np.column_stack([i//20,run])
        levels = np.unique(cell,axis=0)
        nuisance = np.column_stack([(cell==k).all(axis=1) for k in levels]).astype(float)
        if name != 'restricted':
            nuisance = np.column_stack([nuisance,z[i],t.prior_response.values[i]])
            if s.speed is not None:
                nuisance = np.column_stack([nuisance,np.log1p(t.precue_speed.values[i])])
        if name == 'joint_pairs':
            nuisance = np.column_stack([nuisance,np.where(x==1,np.where(t.rt.values[i]<.2,.5,-.5),0.)])
    matrix = np.column_stack([x,nuisance])
    key = name if name in rates else 'adjusted'
    result = np.linalg.lstsq(matrix, y[key], rcond=1e-9)[0][0]
    return i,matrix,y,result


def sample_units(s, beta, rng, repeats):
    u = s.units
    drift = u.drift_ptp.to_numpy()
    stable = (drift<=np.median(drift)) & (u.rate_change.to_numpy()<=.5)
    region = u.region.eq('ACB').values
    regions = [region,~region]
    masks = [r & stable for r in regions]
    if min(m.sum() for m in masks)<3:
        return None
    draws = np.zeros(repeats)
    deletion = []
    a,b = (beta[m].mean() for m in masks)
    for label,r,m,sign in zip(['ACB','CP'],regions,masks,[1,-1]):
        deletion.extend((a-b)+sign*(beta[m].mean()-beta[m])/(m.sum()-1))
        for sorting in ('sua','mua'):
            kind = u.sorting.eq(sorting).values
            n = int((kind & m).sum())
            if n:
                idx = np.flatnonzero(r & kind)
                chosen = rng.random((repeats,len(idx))).argsort(axis=1)[:,:n]
                draws += sign*beta[idx[chosen]].sum(axis=1)/m.sum()
    return dict(all_units=beta[region].mean()-beta[~region].mean(),stable=a-b,
                acb=masks[0].sum(),cp=masks[1].sum(),del_low=min(deletion),del_high=max(deletion)),draws


def contrast(s,task):
    a = s.units.region.eq('ACB').values
    assert a.sum()>=3
    w = a/a.sum()
    if task=='context':
        assert (~a).sum()>=3
        w -= (~a)/(~a).sum()
    return w


def sign_draws(x, y, rows, signs):
    # Re-cluster the original fit with wider blocks. Retain the original pairs and fixed effects.
    z = x[:,1:]
    xy = np.column_stack([x[:,0],y])
    residual = xy-z @ (np.linalg.pinv(z,rcond=1e-9) @ xy)
    coeff = residual[:,0]/(residual[:,0]@residual[:,0])
    return signs[:,rows//40] @ (coeff*residual[:,1])


def verify(args, root, guard):
    paths = get_inputs(args.jobs)
    assert set(paths) == {'behavior','eligibility','regional','cue','context','local_cue'}
    sources = read(paths['eligibility'])
    membership(paths,sources,root)
    data, summaries = {}, []
    for task, test, group in [('regional','base','ACB_minus_CP'), ('cue','engagement','ACB'),
                              ('context','adjusted','ACB_minus_CP'),('local_cue','adjusted','ACB')]:
        p = paths[task]
        r = read(p,'recordings')
        table = r[(r.test==test) & (r.group==group)].set_index('session')
        data[task] = (read(p),table)
        if task in ('context','local_cue'):
            summaries.append(dict(task=task, levels=levels(p), job=p.parents[1].name))
    save(root,'levels',summaries)
    rng = np.random.default_rng(args.seed)
    draw_rng = np.random.default_rng(args.seed+1)
    draws, stable_draws, support, comparisons, checks, composition = {}, {}, [], [], [], []
    for file in sorted(ACTIVE_H5_ROOT.glob('*.h5')):
        guard(root,args.reserve)
        with Recording(file) as rec:
            s = Session(rec,.5)
            key = dict(mouse=s.mouse,session=s.name)
            local = lambda df: df[df.session==s.name].reset_index(drop=True)
            pair, cue = (local(data[k][0]) for k in ['context','local_cue'])
            slow, sizes = direct_support(s,local(sources),pair,cue,data)
            support.append(dict(**key,**sizes))
            hz = lambda a,b: count(s.spikes,s.t.cue.values,a,b)
            pre,post = hz(-.2,0.),hz(0.,.1)
            rates = dict(adjusted=post-pre,absolute_pre=pre,absolute_post=post,earlier_change=pre-hz(-.4,-.2),
                         fine_pre=hz(-.025,0)-hz(-.2,-.1),after_edge=post-hz(-.025,0))
            signs = rng.choice([-1.,1.],(args.repeats+1,(len(s.t)+39)//40))
            signs[0] = 1
            for task, saved, old, region in [('context',pair,'regional','ACB_minus_CP'),
                                             ('local_cue',cue,'cue','ACB')]:
                p = paths[task]
                frame = read(p,'coefficients')
                r = local(read(p,'recordings'))
                r = r[r.group==region].set_index('test')
                for name in r.index:
                    i,x,y,estimate = direct_fit(s,task,name,saved,slow,rates)
                    expected = frame[frame.test==name].set_index('global_unit_id').loc[s.units.global_unit_id,'effect']
                    error = abs(estimate-expected.to_numpy()).max()
                    np.testing.assert_allclose(estimate,expected,rtol=1e-6,atol=1e-6)
                    weights = contrast(s,task)
                    np.testing.assert_allclose(estimate@weights,r.loc[name,'signed_hz'],atol=1e-6)
                    checks.append(dict(**key,task=task,test=name,n=len(i),units=len(estimate),error=error))
                    if name in ('adjusted','joint_pairs'):
                        item = dict(**key,task=task,test=name,rows=len(i),
                                    original=data[old][1].loc[s.name,'signed_hz'],
                                    new=estimate@weights,
                                    misses=(~s.t.responded.iloc[i]).sum() if task=='local_cue' else 0)
                        comparisons.append(item)
                        targets = ['adjusted']
                        if task=='context' and name=='adjusted':
                            targets += ['fine_pre','after_edge']
                        for target in targets:
                            v = sign_draws(x,y[target]@weights,i,signs)
                            if target=='adjusted':
                                np.testing.assert_allclose(v[0],item['new'],atol=1e-6)
                            draws.setdefault((task,name,target,s.mouse),[]).append(v)
                    if name=='adjusted' and task=='context':
                        sample = sample_units(s,estimate,draw_rng,args.repeats)
                        if sample is not None:
                            row, random = sample
                            known = local(read(p,'recordings')).query("group=='stable_difference' and test=='adjusted'")
                            np.testing.assert_allclose(known.signed_hz,[row['stable']],atol=1e-6)
                            stable_draws.setdefault(s.mouse,[]).append(random)
                            composition.append(dict(**key,**row))

    assert len(support)==11
    counts = save(root,'counts',support)
    save(root,'total_counts',[counts.drop(columns=['session','mouse']).sum().to_dict()])
    audit = save(root,'unit_checks',checks)
    save(root,'accuracy',audit.groupby('task').agg(estimates=('units','sum'),max_error=('error','max')).reset_index())
    byrec = save(root,'comparisons',comparisons)
    bymouse = byrec.groupby(['task','test','mouse']).agg(
        n=('session','size'),rows=('rows','sum'),misses=('misses','sum'),
        archived=('original','mean'),now=('new','mean')).reset_index()
    save(root,'common_mice',bymouse)
    save(root,'common',bymouse.groupby(['task','test']).agg(
        recordings=('n','sum'),rows=('rows','sum'),misses=('misses','sum'),
        archived=('archived','mean'),now=('now','mean')).reset_index())
    groups, mouse, pooled = {}, [], []
    for (task,name,target,m),values in draws.items():
        v = np.mean(values,axis=0)
        groups.setdefault((task,name,target),[]).append(v)
        mouse.append(dict(task=task,test=name,endpoint=target,mouse=m,hz=v[0],p40=evaluate(v,True)))
    for (task,name,target),values in groups.items():
        v = np.mean(values,axis=0)
        pooled.append(dict(task=task,test=name,endpoint=target,hz=v[0],p40=evaluate(v,True),
                           mouse_p=mouse_p(np.asarray(values)[:,0])))
    save(root,'wider_mouse',mouse)
    save(root,'wider',pooled)
    table = save(root,'composition',composition)
    out = []
    for m,g in table.groupby('mouse'):
        lo,hi = np.quantile(np.mean(stable_draws[m],axis=0),[.025,.975])
        effect = g.stable.mean()
        out.append(dict(mouse=m,n=len(g),acb=g.acb.sum(),cp=g.cp.sum(),all_units=g.all_units.mean(),
                        stable=effect,sampled_low=lo,sampled_high=hi,
                        drop_low=effect+(g.del_low-g.stable).min()/len(g),
                        drop_high=effect+(g.del_high-g.stable).max()/len(g)))
    save(root,'sampling',out)
    print('All primary supports, images, unit estimates and levels verified', flush=True)
