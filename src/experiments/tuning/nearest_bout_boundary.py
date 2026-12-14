"""Nearest-boundary spike assignment with exact observable-time normalization."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording

EVENT_COLORS = ['#0072b2', '#d55e00']


def assign(times, anchors, kinds):
    distances = np.abs(times[:, None] - anchors[None])
    indices = distances.argmin(axis=1)
    nearest = distances[np.arange(len(times)), indices]
    tied = np.isclose(distances, nearest[:, None], atol=1e-9, rtol=0)
    both = (tied[:, kinds == 0].any(axis=1) & tied[:, kinds == 1].any(axis=1))
    event = kinds[indices].copy()
    event[both] = 2
    return event, times - anchors[indices], indices


def exposure(lower, upper, anchors, kinds, edges):
    """Integrate nearest-boundary Voronoi intervals exactly, including coincident events."""
    unique = np.unique(anchors)
    splits = np.r_[lower, ((unique[:-1] + unique[1:]) / 2), upper]
    splits = np.unique(np.clip(splits, lower, upper))
    totals = np.zeros((2, len(edges)-1))
    tie_seconds = 0.
    for left, right in zip(splits[:-1], splits[1:]):
        event, _, index = assign(np.array([(left+right)/2]), anchors, kinds)
        if event[0] == 2:
            tie_seconds += right-left
            continue
        anchor = anchors[index[0]]
        overlap = np.maximum(0, np.minimum(right, anchor+edges[1:]) - np.maximum(left, anchor+edges[:-1]))
        totals[event[0]] += overlap
    np.testing.assert_allclose(totals.sum()+tie_seconds, upper-lower, atol=1e-8)
    return totals, tie_seconds


def plot(output, bouts, trials, units, counts, exposure_seconds, summary, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times=(examples['edges'][:-1]+examples['edges'][1:])/2
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    ax=axes[0,0]
    for event,color in enumerate(EVENT_COLORS):
        available=(exposure_seconds[:,event]>1e-10).sum(axis=0)
        ax.plot(times,available,color=color,lw=1.8,label=['Onset-assigned','Offset-assigned'][event])
    ax.set(title='Trials contributing at each lag',xlabel='Signed time from assigned boundary (s)',
           ylabel='Trials with observable time',xlim=(-1.5,3))
    ax.axvline(0,color='#777',lw=1)
    ax.legend(frameon=False,fontsize=10)
    ax=axes[0,1]
    for event,color in enumerate(EVENT_COLORS):
        rates=counts[:,:,event].sum(axis=(0,1))/len(units)
        denominator=exposure_seconds[:,event].sum(axis=0)
        rates=np.divide(rates,denominator,out=np.full_like(rates,np.nan,dtype=float),where=denominator>0)
        ax.plot(times,rates,color=color,lw=1.8,label=['Onset-assigned','Offset-assigned'][event])
    ax.axvline(0,color='#777',lw=1)
    ax.set(title='Population · Nearest-boundary firing',xlabel='Signed time from assigned boundary (s)',ylabel='Mean firing rate per neuron (Hz)',xlim=(-1.5,3))
    ax.legend(frameon=False,fontsize=10)
    for ax,unit_id in zip([axes[0,2],axes[1,0],axes[1,1],axes[1,2]],[159,136,132,386]):
        u=int(np.flatnonzero(units.id.to_numpy()==unit_id)[0])
        for event,color in enumerate(EVENT_COLORS):
            denominator=exposure_seconds[:,event].sum(axis=0)
            rates=np.divide(counts[u,:,event].sum(axis=0),denominator,
                            out=np.full_like(denominator,np.nan),where=denominator>0)
            ax.plot(times,rates,color=color,lw=1.8,label=['Onset-assigned','Offset-assigned'][event])
        ax.axvline(0,color='#777',lw=1)
        ax.set(title=f'Unit {unit_id}',xlabel='Signed time from assigned boundary (s)',ylabel='Firing rate (Hz)',xlim=(-1.5,3))
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Assigning spikes to the nearest bout boundary',fontsize=21,y=.98)
    fig.text(.5,.932,'Actual spikes · −0.5 to +3 s from the first bout onset on each trial · All 318 CP/ACB neurons',ha='center',fontsize=12)
    fig.subplots_adjust(left=.065,right=.985,top=.85,bottom=.15,wspace=.30,hspace=.40)
    fig.text(.5,.067,'Each spike assigned once · Rates divided by actual time available to each assignment · 50 ms display bins; no smoothing',ha='center',fontsize=11)
    fig.text(.5,.030,'Coincident onset/offset ties excluded from the two curves. Nearest does not imply event-related; later activity is retained for inspection.',ha='center',fontsize=10,color='#555')
    fig.savefig(output/'nearest_boundary_firing_audit.png',dpi=190,facecolor='white');plt.close(fig)

    # Representative actual trials: choose median-duration single-bout trials by outcome.
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for ax,example in zip(axes,examples['trials']):
        for row,unit_id in enumerate([159,136,132,386]):
            rel,event=example['spikes'][unit_id]
            for kind,color in [(0,EVENT_COLORS[0]),(1,EVENT_COLORS[1]),(2,'#999999')]:
                ax.vlines(rel[event==kind],row-.3,row+.3,color=color,lw=1.4)
        duration=example['duration']
        ax.axvspan(0,duration,color='#eeeeee',zorder=0)
        ax.axvline(0,color='#238b45',lw=1.4,label='Bout onset')
        ax.axvline(duration,color='#7b3294',lw=1.4,label='Bout offset')
        ax.axvline(duration/2,color='#555',ls='--',lw=1.2,label='Nearest-boundary split')
        ax.set(yticks=range(4),yticklabels=['159','136','132','386'],ylabel='Unit',ylim=(3.6,-.6),xlim=(-.5,3),
               title=f'{example["condition"].replace("_"," · ").title()} · trial {example["trial"]} · duration {duration:.3f} s')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='upper right',frameon=False,ncol=3,fontsize=10)
    axes[-1].set_xlabel('Time from bout onset (s)')
    fig.suptitle('Nearest-boundary assignment on actual trials',fontsize=20,y=.98)
    fig.text(.5,.925,'Blue spikes: nearer onset · Orange spikes: nearer offset · Gray shading: lick bout · Dashed line: bout midpoint',ha='center',fontsize=11)
    fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.12,hspace=.40)
    fig.text(.5,.025,'Examples selected by bout duration alone, before looking at spikes; no smoothing or trial averaging.',ha='center',fontsize=10)
    fig.savefig(output/'nearest_boundary_raw_examples.png',dpi=190,facecolor='white');plt.close(fig)


def run(source, output=None):
    source=Path(source);output=Path(output) if output else source/'nearest_boundary_audit'
    output.mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.load(source/'config.yaml')
    bouts=pd.read_csv(source/'included_bouts.csv')
    units=pd.read_csv(source/'transition_sequences/neuron_clusters.csv')
    trials=pd.read_csv(source/'trials.csv')
    assert trials.trial_index.is_unique and units.id.is_unique
    groups=[bouts.loc[bouts.trial_index.eq(trial)].sort_values('onset_s') for trial in trials.trial_index]
    starts=np.array([g.onset_s.iloc[0] for g in groups])
    assert (np.diff(starts)>=3.5).all()
    edges=np.linspace(-3.5,3.5,141)
    counts=np.zeros((len(units),len(trials),2,len(edges)-1),dtype=np.int32)
    exp=np.zeros((len(trials),2,len(edges)-1))
    tied_exp=np.zeros(len(trials))
    assignments=[];neuron_records=[]
    examples={'edges':edges,'trials':[]}
    singles=bouts.loc[bouts.trial_index.map(bouts.groupby('trial_index').size()).eq(1)]
    for outcome in ['reward','omission']:
        part=singles.loc[singles.condition.str.endswith('_'+outcome)]
        example=part.loc[(part.duration_s-part.duration_s.median()).abs().idxmin()]
        examples['trials'].append(dict(trial=int(example.trial_index),condition=example.condition,
                                       duration=float(example.duration_s),spikes={}))
    anchors_by_trial=[];kinds_by_trial=[];eventids_by_trial=[]
    for t,group in enumerate(groups):
        anchors=group[['onset_s','offset_s']].to_numpy().ravel()
        # Remove floating-point differences in genuinely coincident boundaries.
        anchors[1::2]=np.where(np.abs(anchors[1::2]-anchors[::2])<1e-8,anchors[::2],anchors[1::2])
        kinds=np.tile([0,1],len(group))
        anchors_by_trial.append(anchors);kinds_by_trial.append(kinds)
        eventids_by_trial.append(np.repeat(group.event_index.to_numpy(),2))
        exp[t],tied_exp[t]=exposure(starts[t]-.5,starts[t]+3,anchors,kinds,edges)
    with Recording(cfg.recording) as recording:
        origin=float(recording.info['origin_s'])
        bounds=recording.intervals('behavior')-origin
        covered=np.zeros(len(trials),bool)
        for lower,upper in bounds:covered|=(starts-.5>=lower)&(starts+3<=upper)
        assert covered.all()
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id,units.id)
        for u,unit in enumerate(units.itertuples()):
            spikes=recording.spikes(int(unit.source_unit_row))-origin
            totals=np.zeros(3,dtype=int);within=np.zeros(2,dtype=int);late=np.zeros(2,dtype=int)
            raw_late_count=0;raw_near_count=0;raw_late_seconds=0.;raw_near_seconds=0.
            for t,group in enumerate(groups):
                lo,hi=np.searchsorted(spikes,[starts[t]-.5,starts[t]+3],side='left')
                selected=spikes[lo:hi]
                kind,lag,index=assign(selected,anchors_by_trial[t],kinds_by_trial[t])
                totals+=np.bincount(kind,minlength=3)
                for e in [0,1]:
                    counts[u,t,e]=np.histogram(lag[kind==e],bins=edges)[0]
                    within[e]+=np.sum((kind==e)&(np.abs(lag)<=.5))
                    late[e]+=np.sum((kind==e)&(lag>1))
                if len(selected):
                    assignments.append(dict(unit_id=np.full(len(selected),unit.id,dtype=np.int32),
                        trial_index=np.full(len(selected),int(trials.trial_index.iloc[t]),dtype=np.int32),
                        event=kind.astype(np.int8),lag_s=lag.astype(np.float32),
                        bout_event_index=eventids_by_trial[t][index].astype(np.int32)))
                # An unassigned reference: actual spikes after the first offset, within this trial window.
                offset=float(group.offset_s.iloc[0]);upper=starts[t]+3
                for a,b,name in [(offset, min(offset+.5,upper),'near'),(offset+1,upper,'late')]:
                    if b>a:
                        n=int(np.diff(np.searchsorted(spikes,[a,b],side='left'))[0])
                        if name=='near':raw_near_count+=n;raw_near_seconds+=b-a
                        else:raw_late_count+=n;raw_late_seconds+=b-a
                if unit.id in [159,136,132,386]:
                    for example in examples['trials']:
                        if example['trial']==trials.trial_index.iloc[t]:
                            example['spikes'][unit.id]=(selected-starts[t],kind)
            neuron_records.append(dict(unit_id=unit.id,total_spikes=int(totals.sum()),onset_assigned=int(totals[0]),
                offset_assigned=int(totals[1]),tied=int(totals[2]),onset_within_half_s=int(within[0]),
                offset_within_half_s=int(within[1]),onset_later_than_1s=int(late[0]),offset_later_than_1s=int(late[1]),
                first_offset_0_to_half_s_spikes=raw_near_count,first_offset_0_to_half_s_hz=raw_near_count/raw_near_seconds,
                first_offset_after_1s_spikes=raw_late_count,first_offset_after_1s_hz=raw_late_count/raw_late_seconds))
            if (u+1)%100==0 or u+1==len(units):print(f'Assigned raw spikes: {u+1}/{len(units)} neurons',flush=True)
    summary=pd.DataFrame(neuron_records)
    assert counts.sum()==summary.onset_assigned.sum()+summary.offset_assigned.sum()
    cache=output/'cache';cache.mkdir(exist_ok=True)
    np.savez_compressed(cache/'nearest_boundary_spikes.npz',**{key:np.concatenate([part[key] for part in assignments]) for key in assignments[0]})
    np.savez_compressed(cache/'nearest_boundary_counts.npz',counts=counts,exposure_seconds=exp,
                        tied_exposure_seconds=tied_exp,lag_edges_s=edges,
                        unit_ids=units.id.to_numpy(),trial_ids=trials.trial_index.to_numpy())
    summary.to_csv(output/'neuron_spike_assignment_summary.csv',index=False)
    trials.assign(bout_count=[len(g) for g in groups],window_start_s=starts-.5,window_stop_s=starts+3,
                  onset_assigned_seconds=exp[:,0].sum(axis=1),offset_assigned_seconds=exp[:,1].sum(axis=1),
                  tied_seconds=tied_exp).to_csv(output/'trial_assignment_coverage.csv',index=False)
    plot(output,bouts,trials,units,counts,exp,summary,examples)
    totals=summary[['total_spikes','onset_assigned','offset_assigned','tied','onset_within_half_s','offset_within_half_s','offset_later_than_1s']].sum()
    first_offsets=np.array([g.offset_s.iloc[0] for g in groups])
    report=(f'522 trials; 545 included bouts; 499 single-bout and 23 two-bout trials. '
        f'{(bouts.duration_s.abs()<1e-8).sum()} coincident onset/offset bouts. Maximum duration {bouts.duration_s.max():.6f}s. '
        f'No overlapping trial windows. {sum(g.offset_s.max()>starts[t]+3 for t,g in enumerate(groups))} '
        'second-bout offsets beyond the first-onset +3s window.\n\n'+totals.to_string()+'\n\nExample units:\n'+
        summary.loc[summary.unit_id.isin([159,136,132,386])].to_string(index=False)+'\n')
    (output/'results_summary.txt').write_text(report)
    (output/'methods.txt').write_text(
        'All 318 CP/ACB neurons, 522 original trials. Analyze actual spikes in [-0.5,+3) s '
        'from first included bout onset in each trial. Every spike counted once; trial windows '
        'are nonoverlapping and fully observed. Candidate boundaries are onsets and offsets '
        'of included bouts assigned to that trial. For each spike choose minimum absolute time '
        'distance, retaining its signed lag and bout ID. Coincident boundaries (within 1e-8 s) '
        'are canonicalized; equidistant onset/offset assignments (tolerance 1e-9 s) receive '
        'event=2, neither onset nor offset. event=0 onset, event=1 offset. For a single '
        'nonzero-duration bout the split is its midpoint. This is a proximity assignment, '
        'not a fitted or causal event-encoding classification. No distance cutoff imposed. '
        'Save raw spike assignments for subsequent trial-resolved analysis. Display 50 ms '
        'histograms without smoothing. Rates divide spike counts by actual assignable time '
        'for that event/lag bin, integrated exactly over boundary Voronoi intervals in each '
        'trial window. Population rates average all 318 neurons equally. Late reference '
        'rates count actual spikes relative to the FIRST bout offset, irrespective of '
        'nearest assignment, within available onset-based window; may include other activity. '
        'These are descriptive rates, not significance tests of offset locking. Example '
        'trials chosen closest to median single-bout duration separately by outcome.\n')
    print(report,flush=True);print(output,flush=True)
