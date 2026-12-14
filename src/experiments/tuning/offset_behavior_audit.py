"""Inspect raw licking before choosing the bout alignment for neural analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.recording import Recording


def detect(contacts,gap):
    first=np.flatnonzero(np.r_[True,np.diff(contacts)>gap])
    last=np.r_[first[1:]-1,len(contacts)-1]
    return first,last


def run(cfg):
    source=Path(cfg.source);output=Path(cfg.output)/'behavior_audit'
    output.mkdir(parents=True,exist_ok=True)
    trials=pd.read_csv(source/'trials.csv')
    saved=OmegaConf.load(source/'config.yaml')
    with Recording(cfg.recording) as rec:
        if rec.identity!=saved.source_identity:raise ValueError('Recording provenance mismatch')
        origin=float(rec.info['origin_s'])
        left=np.sort(rec.events('left_lick')-origin);right=np.sort(rec.events('right_lick')-origin)
        contacts=np.sort(np.r_[left,right])
        behavior=rec.intervals('behavior')-origin
    starts,ends=detect(contacts,float(cfg.bout_gap_s))
    bouts=[];rows=[];intervals=[]
    for trial in trials.itertuples():
        indices=np.flatnonzero((contacts[starts]>=trial.goCue_start_time)&(contacts[starts]<trial.stop_time))
        # Inspect every post-cue bout, including isolated later contacts.
        local=[]
        for k,index in enumerate(indices):
            a,b=int(starts[index]),int(ends[index]);onset,offset=contacts[a],contacts[b]
            record=dict(stored_trial_index=int(trial.stored_trial_index),choice='Left' if trial.animal_response==0 else 'Right',
                outcome='Reward' if trial.rewarded else 'Omission',bout_number=k+1,onset_s=onset,offset_s=offset,
                onset_after_cue_s=onset-trial.goCue_start_time,offset_after_cue_s=offset-trial.goCue_start_time,
                duration_s=offset-onset,licks=b-a+1,
                confirmed_end=bool(b+1<len(contacts) and contacts[b+1]-offset>cfg.bout_gap_s),
                offset_window_complete=any(offset+cfg.offset_start_s>=low and offset+cfg.offset_stop_s<=high for low,high in behavior))
            bouts.append(record);local.append(record)
            if k==0:
                intervals.extend(dict(choice=record['choice'],outcome=record['outcome'],interval_s=v) for v in np.diff(contacts[a:b+1]))
        row=trial._asdict()
        row.update(choice='Left' if trial.animal_response==0 else 'Right',outcome='Reward' if trial.rewarded else 'Omission',
                   bout_count=len(local),precue_bout_overlaps_cue=bool(np.any((contacts[starts]<trial.goCue_start_time)&(contacts[ends]>=trial.goCue_start_time))))
        if local:
            primary=local[0]
            row.update(first_onset_s=primary['onset_s'],first_offset_s=primary['offset_s'],
                first_duration_s=primary['duration_s'],first_licks=primary['licks'],
                offset_after_cue_s=primary['offset_after_cue_s'],first_confirmed=primary['confirmed_end'],
                offset_window_complete=primary['offset_window_complete'],
                first_has_most_licks=primary['licks']==max(b['licks'] for b in local),
                first_has_longest_duration=primary['duration_s']==max(b['duration_s'] for b in local),
                first_fraction_of_trial_licks=primary['licks']/sum(b['licks'] for b in local),
                first_onset_minus_outcome_s=primary['onset_s']-trial.outcome_time,
                first_offset_minus_outcome_s=primary['offset_s']-trial.outcome_time)
        rows.append(row)
    frame=pd.DataFrame(rows);events=pd.DataFrame(bouts);ili=pd.DataFrame(intervals)
    frame.to_csv(output/'first_bout_trials.csv',index=False)
    events.to_csv(output/'all_postcue_bouts.csv',index=False)
    summaries=[]
    for (choice,outcome),g in frame.groupby(['choice','outcome']):
        summaries.append(dict(choice=choice,outcome=outcome,trials=len(g),single_bout=int(g.bout_count.eq(1).sum()),
            multiple_bouts=int(g.bout_count.gt(1).sum()),no_bout=int(g.bout_count.eq(0).sum()),
            median_duration_s=g.first_duration_s.median(),duration_q25=g.first_duration_s.quantile(.25),duration_q75=g.first_duration_s.quantile(.75),
            duration_q05=g.first_duration_s.quantile(.05),duration_q95=g.first_duration_s.quantile(.95),
            duration_under_half_second=g.first_duration_s.lt(.5).mean(),median_licks=g.first_licks.median(),
            first_has_most_licks=g.first_has_most_licks.mean(),median_first_lick_fraction=g.first_fraction_of_trial_licks.median(),
            median_onset_minus_outcome_s=g.first_onset_minus_outcome_s.median(),
            median_offset_after_cue_s=g.offset_after_cue_s.median(),
            median_interlick_s=ili.loc[ili.choice.eq(choice)&ili.outcome.eq(outcome),'interval_s'].median()))
    summary=pd.DataFrame(summaries);summary.to_csv(output/'behavior_summary.csv',index=False)
    # Does the single dominant-bout picture depend strongly on a particular gap threshold?
    sensitivity=[]
    for gap in [.3,.5,.75]:
        a,b=detect(contacts,gap)
        for trial in trials.itertuples():
            ids=np.flatnonzero((contacts[a]>=trial.goCue_start_time)&(contacts[a]<trial.stop_time))
            sensitivity.append(dict(gap_s=gap,choice='Left' if trial.animal_response==0 else 'Right',outcome='Reward' if trial.rewarded else 'Omission',
                bouts=len(ids),first_duration_s=contacts[b[ids[0]]]-contacts[a[ids[0]]] if len(ids) else np.nan))
    pd.DataFrame(sensitivity).groupby(['gap_s','choice','outcome']).agg(median_bouts=('bouts','median'),single_bout_fraction=('bouts',lambda s:s.eq(1).mean()),
        median_first_duration_s=('first_duration_s','median')).to_csv(output/'gap_sensitivity.csv')
    plot(frame,contacts,summary,output)
    extras=events.loc[events.bout_number.gt(1)]
    print(summary.round(4).to_string(index=False))
    print(f'All trials: {frame.bout_count.eq(1).sum()} single-bout, {frame.bout_count.gt(1).sum()} multi-bout, {frame.bout_count.eq(0).sum()} no-bout.')
    print(f'Additional bouts: {len(extras)}; single contacts: {extras.licks.eq(1).sum()}; median duration {extras.duration_s.median():.3f}s; median licks {extras.licks.median():g}.')
    print(f'First bout has most licks: {frame.first_has_most_licks.mean():.3%}; ±1s offset coverage: {frame.offset_window_complete.mean():.3%}.')
    print(output/'licking_audit.png',flush=True)
    return frame


def plot(frame,contacts,summary,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(15,10),gridspec_kw={'width_ratios':[1,1,1]})
    for row,outcome in enumerate(['Reward','Omission']):
        for col,side in enumerate(['Left','Right']):
            ax=axes[row,col];part=frame.loc[frame.choice.eq(side)&frame.outcome.eq(outcome)]
            for y,trial in enumerate(part.itertuples()):
                relative=contacts-trial.goCue_start_time
                local=relative[(relative>=-.5)&(relative<=3)]
                ax.scatter(local,np.full(len(local),y),s=2,color='#202020',linewidths=0,rasterized=True)
                ax.scatter(trial.first_offset_s-trial.goCue_start_time,y,s=6,color='#9e50ba',linewidths=0)
            ax.axvline(0,color='#009e73',lw=1)
            ax.set(title=f'{side} · {outcome} ({len(part)} trials)',xlim=(-.5,3),ylim=(len(part)-.5,-.5),xlabel='Time from cue (s)',ylabel='Trial within condition · first → last')
        ax=axes[row,2]
        for side,color in [('Left','#3274a1'),('Right','#bc518c')]:
            part=frame.loc[frame.choice.eq(side)&frame.outcome.eq(outcome)]
            x=np.sort(part.first_duration_s.dropna())
            ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',color=color,label=side)
        ax.set(title=f'{outcome} · First-bout duration',xlabel='First-to-last lick duration (s)',ylabel='Fraction of trials',xlim=(0,2.6),ylim=(0,1.02))
        ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Raw licking audit before neural analysis',fontsize=19)
    fig.tight_layout(rect=(0,.10,1,.94),h_pad=2)
    fig.text(.03,.025,'Black ticks: actual lick contacts from either spout; purple: first post-cue bout offset; green: cue. No smoothing.\n'
             'A bout ends at the last contact before >0.5 s without licking. Duration is first-to-last contact, excluding the confirming pause.\n'
             'All 522 embedding trials shown in chronological order within condition. Full-trial bout counts are saved separately.',fontsize=10)
    fig.savefig(output/'licking_audit.png',dpi=180);plt.close(fig)
