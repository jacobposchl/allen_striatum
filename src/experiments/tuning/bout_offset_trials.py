"""Match cue-trial rows to the last lick of their first post-cue bout."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.recording import Recording
from src.experiments.tuning.cue_lick_trials import render_paired_trials


def run(cfg, reference_id=598):
    source=Path(cfg.output).parent/'cue_lick_trials'
    output=source/'bout_offset'
    (output/'cache').mkdir(parents=True,exist_ok=True)
    trials=pd.read_csv(source/'displayed_trials.csv')
    with np.load(source/'cache/trial_lick_counts.npz') as data:
        edges=data['edges_s']
        np.testing.assert_array_equal(trials.stored_trial_index,data['stored_trial_index'])
    gap=float(cfg.bout_gap_s)
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        bounds=rec.intervals('behavior')-origin
        contacts=np.sort(np.concatenate([rec.events(side+'_lick') for side in ['left','right']]))-origin
        starts=np.flatnonzero(np.r_[True,np.diff(contacts)>gap])
        ends=np.r_[starts[1:]-1,len(contacts)-1]
        records=[]
        for row in trials.itertuples():
            b=np.searchsorted(contacts[starts],row.goCue_start_time)
            record=dict(stored_trial_index=row.stored_trial_index,status='no_postcue_bout')
            if b<len(starts) and contacts[starts[b]]<row.stop_time:
                start,end=contacts[starts[b]],contacts[ends[b]]
                record.update(bout_start_s=start,bout_offset_s=end,bout_duration_s=end-start,
                              bout_licks=int(ends[b]-starts[b]+1),offset_after_cue_s=end-row.goCue_start_time)
                # Use globally detected bouts, not an artificial cutoff at trial end.
                complete=any(end+edges[0]>=a and end+edges[-1]<=z and start>=a for a,z in bounds)
                confirmed=ends[b]+1<len(contacts) and contacts[ends[b]+1]-end>gap
                record['status']='included' if complete and confirmed else 'incomplete_behavior_window_or_offset'
                assert np.all(np.diff(contacts[starts[b]:ends[b]+1])<=gap)
            records.append(record)
        audit=pd.DataFrame(records)
        trials=trials.merge(audit,on='stored_trial_index',how='left',validate='one_to_one',sort=False)
        audit.to_csv(output/'alignment_audit.csv',index=False)
        trials=trials[trials.status.eq('included')].reset_index(drop=True)
        assert trials.goCue_start_time.is_monotonic_increasing and trials.stored_trial_index.is_unique
        aligned_edges=trials.bout_offset_s.to_numpy()[:,None]+edges
        lick_counts=np.diff(np.searchsorted(contacts,aligned_edges,side='left'),axis=1)
        selected=rec.units[rec.units.id.astype(str).eq(str(reference_id))]
        if len(selected)!=1:
            raise ValueError('Expected one reference neuron')
        unit=selected.iloc[0]
        spikes=rec.spikes(int(unit.source_unit_row))-origin
        spike_counts=np.diff(np.searchsorted(spikes,aligned_edges,side='left'),axis=1)
        for times,counts in [(contacts,lick_counts),(spikes,spike_counts)]:
            for i in range(len(trials)):
                # Check every bin independently in relative time.
                local=times[(times>=aligned_edges[i,0])&(times<aligned_edges[i,-1])]
                np.testing.assert_array_equal(counts[i],np.histogram(local,bins=aligned_edges[i])[0])
        for offset in trials.bout_offset_s:
            assert np.any(contacts==offset)
            assert not np.any((contacts>offset)&(contacts<=offset+gap))
    trials.to_csv(output/'displayed_trials.csv',index=False)
    np.savez_compressed(output/'cache/paired_counts.npz',lick_counts=lick_counts,spike_counts=spike_counts,
                        edges_s=edges,stored_trial_index=trials.stored_trial_index.to_numpy(),offset_s=trials.bout_offset_s.to_numpy())
    render_paired_trials(output,trials,lick_counts,spike_counts,edges,unit.ccf_acronym,reference_id,
                         'bout offset',f'bout_offset_lick_neuron_{reference_id}_paired',
                         f'First post-cue bout; offset = last lick before >{gap:g} s without either-spout licking.')
    print(audit.status.value_counts().to_string())
    print(trials.groupby('condition').agg(trials=('stored_trial_index','size'),median_offset_after_cue_s=('offset_after_cue_s','median'),median_bout_duration_s=('bout_duration_s','median')).to_string())
