"""Pre-fit source-clock audit. No outcome or future behavior in trial inclusion."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.data.io import ACTIVE_H5_ROOT
from src.data.recording import Recording
from src.data.task import selected_units
from .behavior import save
from .checks import check_reference
from .observations import covered, contacts


def roster(rec):
    _, units = selected_units(rec)
    u = units[['global_unit_id','source_unit_row','ccf_acronym','decoder_label','label','drift_ptp']].copy()
    u = u.rename(columns={'ccf_acronym':'region','decoder_label':'sorting'})
    u['sorting'] = u.sorting.str.lower()
    return u.assign(session=rec.path.stem,mouse=str(rec.info['animal']))


def eligible(rec, units):
    t = rec.trials
    cue = t.goCue_start_time.to_numpy(float)
    start = t.start_time.to_numpy(float)
    delay = t.delay_start_time.to_numpy(float)
    timing = np.isfinite(start+delay+cue) & (start<=delay) & (delay<cue) & (start<=cue-.5)
    bounds = covered(rec._interval('spikes/domain'),cue-.2,cue)
    observed = covered(rec.intervals('behavior'),cue-.5,cue)
    supported = all((units.region==r).sum()>=3 for r in ['ACB','CP'])
    return pd.DataFrame(dict(order=np.arange(len(cue)),id=t.id,cue=cue,start=start,delay=delay,
                             timing=timing,bounds=bounds,behavior=observed,regional=supported,
                             include=timing & bounds & observed & supported))


def labels(rec):
    t = rec.trials
    c,r = t.goCue_start_time.to_numpy(float),t.reward_outcome_time.to_numpy(float)
    response = t.animal_response.isin([0,1]).values
    assert np.all(t.animal_response.isin([0,1,2])) and np.isfinite(r[response]).all()
    bad = response & (r<c)
    fast = response & (r>=c) & (r<c+.2)
    early = fast & (r<c+.1)
    return pd.DataFrame(dict(response=response,miss=~response,bad=bad,fast=fast,early=early,
                             usual_fast=fast & ~early,slow=response & (r>=c+.2),rt=(r-c)))


def source_metadata(rec):
    path = Path(rec.info.get('source','')).resolve()
    root = Path('/home/jposchl/data/raw/dynamic_foraging_raw').resolve()
    info = {}
    if path.is_relative_to(root) and path.is_dir():
        for key in ('intervals/trials/go_cue_start_time','intervals/trials/reward_outcome_time',
                    'units/spike_times','acquisition','stimulus/presentation'):
            base = path/key
            attrs = {}
            for name in ['.zattrs','zarr.json']:
                p = base/name
                if p.is_file() and p.stat().st_size<100000:
                    data = json.loads(p.read_text())
                    attrs = data.get('attributes', data)
                    break
            info[key] = dict(description=str(attrs.get('description',''))[:500],
                             groups=[d.name for d in base.iterdir() if d.is_dir()][:80]
                             if base.is_dir() and key in ('acquisition','stimulus/presentation') else [])
    return info


def verify(args, root, guard):
    meta, units, records, clocks, trials = [], [], [], [], []
    for path in sorted(ACTIVE_H5_ROOT.glob('*.h5')):
        guard(root,args.reserve)
        with Recording(path) as rec:
            u = roster(rec)
            units.append(u)
            key = dict(session=path.stem, mouse=str(rec.info['animal']))
            t = rec.trials
            flags = eligible(rec,u)
            outcome = labels(rec)
            c = flags.cue.values
            assert np.all(np.diff(c)>0)
            assert np.all(t.stop_time.values[:-1] <= flags.start.values[1:])
            assert np.all(t.stop_time.values[:-1] <= c[1:])
            licks = np.sort(np.concatenate([rec.events(k+'_lick') for k in ['left','right']]))
            pre = contacts(licks,c-.5,c)
            e = contacts(licks,c,c+.1)
            trial = pd.concat([flags,outcome],axis=1).assign(**key,precue=pre,early_contacts=e)
            trials.append(trial)
            file = rec.file
            cue = file['trials/goCue_start_time']
            index = file['spike_index']
            x = index['timestamps']
            mapping = json.loads(file['trials'].attrs['source_field_mapping_json'])
            assert mapping['go_cue_start_time']=='goCue_start_time'
            assert rec.info['clock']['clock_scale']==1 and rec.info['session_offset_s']==0
            sensor = [k for k in list(file['events'])+list(rec.signal_names('full'))+list(file['trials'])
                      if re.search('cue|aud|sound|microp|sync|photod|tone|ttl',k,re.I)]
            exact, pre1, post1, sampled = 0,0,0,[]
            for row in u.source_unit_row:
                times = rec.spikes(int(row))
                assert np.all(np.diff(times)>=0)
                exact += int((np.searchsorted(times,c,'right')-np.searchsorted(times,c)).sum())
                pre1 += int(contacts(times,c-.001,c).sum())
                post1 += int(contacts(times,c,c+.001).sum())
                sampled.extend(times[:24])
            timing = dict(**key,method=rec.info['clock']['clock_method'],scale=rec.info['clock']['clock_scale'],
                          shift=rec.info['session_offset_s'],schema=str(file.attrs.get('active_schema_version')),
                          reference=str(file.attrs.get('time_reference')),index_reference=str(index.attrs.get('time_reference')),
                          cue_dtype=str(cue.dtype),spike_dtype=str(x.dtype),
                          cue_ulp_ns=np.spacing(c.max())*1e9,spike_ulp_ns=np.spacing(np.max(sampled))*1e9,
                          grid_us_error=np.max(np.abs(c*1e6-np.rint(c*1e6))),
                          at_boundary=exact,prior_ms=pre1,after_ms=post1,
                          nearest_registration_ms=1000*np.min(abs(outcome.rt[outcome.response])),
                          fastest_ms=1000*outcome.rt[outcome.response].min(),
                          gap_s=np.diff(c).min(),correction_fields='|'.join(str(r.get('field')) for r in
                                                                        rec.info.get('timing_corrections',[])),
                          sensor_candidates='|'.join(sensor))
            clocks.append(timing)
            raw = source_metadata(rec)
            meta.append(dict(file=path.name,identity=rec.identity,trials=len(t),choices=int(outcome.response.sum()),
                             rewards=int((t.rewarded_historyL.eq(1)|t.rewarded_historyR.eq(1)).sum()),
                             raw_metadata=raw,events=list(file['events']),mapping=mapping,
                             info_keys=list(rec.info),cue_attrs={k:str(v)[:300] for k,v in cue.attrs.items()}))
            counts = {r: int(u.region.eq(r).sum()) for r in ['CP','ACB']}
            records.append(dict(**key,**counts,n=len(t),included=int(flags.include.sum()),
                                invalid_timing=int((~flags.timing).sum()),no_spikes=int((~flags.bounds).sum()),
                                no_behavior=int((~flags.behavior).sum()),too_few=int((~flags.regional).sum())))
    all_units,all_rows = pd.concat(units),pd.concat(trials)
    assert len(all_units)==856 and len(all_rows)==5196 and len(meta)==11
    evidence = check_reference(all_units,meta)
    with (root/'sources.json').open('x') as f:
        json.dump(dict(meta=meta,reference=evidence),f,indent=2)
    save(root,'roster',all_units)
    save(root,'trials',all_rows)
    save(root,'counts',records)
    times = save(root,'clocks',clocks)
    rows = []
    for name, g in [('all',all_rows),('eligible',all_rows[all_rows.include])]:
        assert np.all(g[['bad','miss','fast','slow']].sum(axis=1)==1)
        rows.append(dict(sample=name,n=len(g),sessions=g.session.nunique(),mice=g.mouse.nunique(),
                         miss=g.miss.sum(),negative=g.bad.sum(),fast=g.fast.sum(),early=g.early.sum(),
                         usual_fast=g.usual_fast.sum(),slow=g.slow.sum(),pre=g.precue.gt(0).sum(),
                         contact_100=g.early_contacts.gt(0).sum(),min_rt_ms=1000*g.rt[g.response].min()))
    save(root,'totals',rows)
    print('Clock audit',times[['schema','method','scale','shift','reference','index_reference',
          'cue_dtype','spike_dtype','sensor_candidates','correction_fields']].drop_duplicates().to_csv(index=False))
    print('Aggregate edges',times[['at_boundary','prior_ms','after_ms']].sum().to_dict())
    print('Max',times[['grid_us_error','cue_ulp_ns','spike_ulp_ns']].max().to_dict())
    print('Source example',meta[0]['raw_metadata'],meta[0]['events'],meta[0]['cue_attrs'],flush=True)
