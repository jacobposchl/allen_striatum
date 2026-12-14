"""Find trials where neurons concurrently match their cluster's modal timing state."""
from pathlib import Path
import numpy as np
import pandas as pd
from .bout_event_peak_timing import peak_timing
from .peak_timing_transitions import peak_states, STATE_NAMES


def run(source):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source=Path(source)
    output=source/'transition_sequences/preferred_phase_matches'
    output.mkdir(parents=True,exist_ok=True)
    assignments=pd.read_csv(source/'transition_sequences/neuron_clusters.csv').set_index('id')
    trials=pd.read_csv(source/'trials.csv')
    with np.load(source/'cache/peak_timing.npz') as cache:
        ids=cache['unit_ids'];events=cache['event_types'].tolist()
        latency,_=peak_timing(cache['trial_rate_hz'],cache['offsets_s'])
    selected=assignments.loc[ids,'cluster'].to_numpy()>0
    clusters=assignments.loc[ids[selected],'cluster'].to_numpy()
    states=peak_states(latency[:,selected].transpose(1,0,2))
    groups=sorted(np.unique(clusters))
    preferences=[];records=[];match_masks=[]
    for e,event in enumerate(events):
        matches=np.zeros(states.shape[:2],dtype=bool)
        row=trials[['trial_index','onset_s','condition']].copy()
        row['minute']=row.onset_s/60
        row['event']=event
        fractions=[];defined_fractions=[]
        for g in groups:
            members=clusters==g
            values=states[members,:,e]
            defined=values>=0
            counts=np.stack([(values==s).sum(axis=1) for s in range(3)],axis=1)
            occupation=(counts/defined.sum(axis=1)[:,None]).mean(axis=0)
            preference=int(occupation.argmax())
            preferences.append(dict(event=event,cluster=g,neurons=int(members.sum()),
                preferred_state=STATE_NAMES[preference],before_fraction=occupation[0],
                near_fraction=occupation[1],after_fraction=occupation[2],
                preference_margin=float(np.sort(occupation)[-1]-np.sort(occupation)[-2])))
            matches[members]=values==preference
            matching=(values==preference).sum(axis=0)
            support=defined.sum(axis=0)
            row[f'C{g}_matching']=matching
            row[f'C{g}_total']=int(members.sum())
            row[f'C{g}_defined']=support
            row[f'C{g}_fraction_all_members']=matching/members.sum()
            row[f'C{g}_fraction_defined']=np.divide(matching,support,out=np.full(len(trials),np.nan),where=support>0)
            fractions.append(matching/members.sum())
            defined_fractions.append(row[f'C{g}_fraction_defined'].to_numpy())
        row['total_matching']=matches.sum(axis=0)
        row['total_neurons']=len(clusters)
        row['total_defined']=(states[...,e]>=0).sum(axis=0)
        row['all_neurons_match']=matches.all(axis=0)
        row['all_defined_neurons_match']=(row.total_matching==row.total_defined)&(row.total_defined>0)
        row['minimum_cluster_fraction']=np.min(fractions,axis=0)
        row['all_clusters_strict_majority']=np.all(np.array(fractions)>.5,axis=0)
        row['all_clusters_majority_among_defined']=np.all(np.array(defined_fractions)>.5,axis=0)
        records.append(row)
        match_masks.append(matches)
    result=pd.concat(records,ignore_index=True)
    prefs=pd.DataFrame(preferences)
    result.to_csv(output/'trial_preferred_phase_matches.csv',index=False)
    prefs.to_csv(output/'cluster_preferred_phases.csv',index=False)
    candidates=result[result.all_clusters_strict_majority].copy()
    candidates.to_csv(output/'simultaneous_cluster_majorities.csv',index=False)
    best=result.sort_values(['minimum_cluster_fraction','total_matching'],ascending=False).groupby('event',sort=False).head(5)
    best.to_csv(output/'closest_trials.csv',index=False)
    assert not result.all_neurons_match.any() or (result.loc[result.all_neurons_match,'total_matching']==len(clusters)).all()
    assert (result.total_matching<=result.total_defined).all()
    assert np.array_equal(result.all_clusters_strict_majority,result.minimum_cluster_fraction>.5)

    fig,axes=plt.subplots(1,2,figsize=(17,6),gridspec_kw={'width_ratios':[5,6]})
    for e,event in enumerate(events):
        ax=axes[e]
        if event=='onset':
            shown=best[best.event==event].sort_values('minute')
        else:
            shown=candidates[candidates.event==event].sort_values('minute')
            if shown.empty:shown=best[best.event==event].sort_values('minute')
        matrix=np.stack([shown[f'C{g}_fraction_all_members'] for g in groups])
        image=ax.imshow(matrix*100,aspect='auto',cmap='Blues',vmin=0,vmax=100)
        for i,g in enumerate(groups):
            for j,trial in enumerate(shown.itertuples()):
                matching=getattr(trial,f'C{g}_matching');total=getattr(trial,f'C{g}_total')
                ax.text(j,i,f'{matching}/{total}\n{matching/total:.0%}',ha='center',va='center',
                        color='white' if matching/total>.6 else 'black',fontsize=12)
        labels=[]
        for trial in shown.itertuples():
            choice,outcome=trial.condition.split('_')
            labels.append(f'{trial.minute:.2f} min\nTrial {trial.trial_index}\n{choice[0].upper()} · {outcome}')
        ax.set_xticks(range(len(shown)),labels,fontsize=10)
        local=prefs[prefs.event==event].set_index('cluster')
        ax.set_yticks(range(len(groups)),[f'C{g} → {local.loc[g,"preferred_state"]}\n(n={local.loc[g,"neurons"]})' for g in groups])
        subtitle='Closest balanced matches; none has all groups >50%' if event=='onset' else f'{len(candidates[candidates.event==event])} trials with every group >50%'
        ax.set_title(f'Bout {event}\n{subtitle}',fontsize=12,pad=16)
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('December 10 · Simultaneous matches to each cluster’s preferred phase',fontsize=20,y=.97)
    fig.text(.5,.88,'Each cell: matching neurons / ALL neurons in that cluster · Undefined peaks do not count as matches',ha='center',fontsize=12)
    fig.subplots_adjust(left=.09,right=.94,top=.74,bottom=.25,wspace=.25)
    cax=fig.add_axes([.30,.10,.40,.025])
    fig.colorbar(image,cax=cax,orientation='horizontal',label='Cluster members matching preferred phase (%)')
    fig.text(.5,.015,'Preferred phase = most frequent defined state, averaging neurons equally across the whole recording. Trials use individual-trial estimates.',ha='center',fontsize=10)
    fig.savefig(output/'simultaneous_preferred_phase_matches.png',dpi=180,facecolor='white')
    plt.close(fig)

    joint=np.stack(match_masks,axis=-1).all(axis=-1)
    report=[]
    for event in events:
        part=result[result.event==event]
        maximum=part.sort_values('total_matching',ascending=False).iloc[0]
        balanced=part.sort_values(['minimum_cluster_fraction','total_matching'],ascending=False).iloc[0]
        report.append(f'{event}: all neurons match={part.all_neurons_match.sum()}, '
                      f'all defined neurons match={part.all_defined_neurons_match.sum()}, '
                      f'all clusters >50% of ALL members={part.all_clusters_strict_majority.sum()}, '
                      f'all clusters >50% among defined only={part.all_clusters_majority_among_defined.sum()}.')
        report.append(f'Maximum overall: trial {maximum.trial_index}, {maximum.minute:.3f} min, '
                      f'{maximum.total_matching}/{len(clusters)} match ({maximum.total_defined} defined). '
                      f'Best balanced: trial {balanced.trial_index}, {balanced.minute:.3f} min, '
                      f'{balanced.total_matching}/{len(clusters)} match; lowest cluster {balanced.minimum_cluster_fraction:.1%}.')
    report.append(f'Exact simultaneous match for onset AND offset: {joint.all(axis=0).sum()} trials; '
                  f'maximum joint matching neurons={joint.sum(axis=0).max()}/{len(clusters)}.')
    text='\n'.join(report)+'\n\n'+prefs.to_string(index=False)+'\n\n'+candidates.to_string(index=False)
    (output/'summary.txt').write_text(text+'\n')
    (output/'methods.txt').write_text(
        'Reuse exploratory clusters from single-trial joint onset/offset transitions, with 145 assigned '
        'neurons. The other 173 neurons have insufficient transition coverage and no assigned cluster; '
        'do not invent a preferred cluster phase for them. For each event and neuron, count before/near/after '
        'states over all included recording trials, normalize over defined states, then average these '
        'fractions equally within each cluster. Preferred phase is the largest of the three averages, '
        'without conditioning on choice/outcome. Test exact neuron-level matches and simultaneous '
        'strict majorities (>50%) of ALL members within each cluster; undefined peaks count against '
        'a match, not as evidence of the opposite phase. Also save a separate defined-only denominator '
        'comparison. Best balanced match maximizes the smallest cluster match fraction; total matching '
        'neurons breaks ties. Times are the first included bout onset within each trial relative to '
        'recording origin. Source trial indices are zero-based. Descriptive reuse of clusters and '
        'preferences learned from this recording, not held-out validation or a test of significance. '
        'The offset preference of C3 is weak; inspect the occupancy fractions and preference margin.\n')
    print('\n'.join(report),flush=True)
    print(prefs.to_string(index=False),flush=True)
    print(candidates[['trial_index','minute','condition','event','C1_matching','C2_matching','C3_matching','total_matching']].to_string(index=False),flush=True)
    print(output,flush=True)
