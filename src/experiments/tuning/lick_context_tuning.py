"""Fixed-unit lick tuning across trial contexts, time, and locally matched bouts."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.lick_lag_drift import correlation_from_moments
from src.experiments.tuning.movement_licking import moving_average
from src.experiments.tuning.running_correlation import common_lag_mask

CONDITIONS=['outside','trial_all','left_reward','left_omission','right_reward','right_omission']


def profile_correlations(x,y,masks,times,lags,starts,stops,cfg):
    blocks=(times/cfg.nuisance_block_s).astype(int)
    block_centers=(np.arange(blocks.max()+1)+.5)*cfg.nuisance_block_s
    windows=[np.flatnonzero((block_centers>=a)&(block_centers<b)) for a,b in zip(starts,stops)]
    full=np.full((2,len(masks),len(y),len(lags)),np.nan)
    local=np.full((2,len(masks),len(windows),len(y),len(lags)),np.nan)
    for context,mask in enumerate(masks):
        anchors=[np.flatnonzero(mask&(blocks==b)) for b in range(len(block_centers))]
        n=np.array([len(ids) for ids in anchors])
        for k,lag in enumerate(lags):
            sx=np.zeros((len(anchors),1,1));sy=np.zeros((len(anchors),1,len(y)))
            sxx=np.zeros_like(sx);syy=np.zeros_like(sy);sxy=np.zeros_like(sy)
            for b,ids in enumerate(anchors):
                if not len(ids):continue
                xx,yy=x[ids],y[:,ids+lag]
                sx[b,0,0]=xx.sum();sxx[b,0,0]=xx@xx
                sy[b,0]=yy.sum(1);syy[b,0]=(yy*yy).sum(1);sxy[b,0]=yy@xx
            full[:,context,:,k]=correlation_from_moments(n,sx,sy,sxx,syy,sxy)[:,0]
            for w,ids in enumerate(windows):
                local[:,context,w,:,k]=correlation_from_moments(n[ids],sx[ids],sy[ids],sxx[ids],syy[ids],sxy[ids])[:,0]
    return full,local


def run(cfg):
    require_compute()
    source,output=Path(cfg.source),Path(cfg.output)
    if output.exists():raise FileExistsError(output)
    old_settings=OmegaConf.load(source/'config.yaml')
    old_units=pd.read_csv(source/'units.csv')
    summary=pd.read_csv(source/'unit_summary.csv').query("side=='both'").set_index('unit_index')
    keep=(summary.block_centered_peak_r.abs()>=cfg.minimum_abs_r)&summary.block_centered_peak_lag_s.abs().between(cfg.minimum_abs_lag_s,cfg.maximum_abs_lag_s)
    selected=summary.index[keep].to_numpy()
    selected=selected[np.argsort(summary.loc[selected,'block_centered_peak_lag_s'])]
    units=old_units.iloc[selected].copy().reset_index(drop=True)
    units['original_unit_index']=selected
    units['outside_selection_r']=summary.loc[selected,'block_centered_peak_r'].to_numpy()
    units['outside_selection_lag_s']=summary.loc[selected,'block_centered_peak_lag_s'].to_numpy()
    units['association_group']=np.where(units.outside_selection_lag_s<0,'pre','post')
    dt=float(cfg.bin_size_s);half=int(cfg.smooth_bins)//2
    lag_bins=np.arange(-round(cfg.maximum_lag_s/dt),round(cfg.maximum_lag_s/dt)+1)
    lags=lag_bins*dt
    with Recording(cfg.recording) as recording:
        if recording.identity!=old_settings.source_identity:raise ValueError('Recording changed from source selection')
        origin=float(recording.info['origin_s']);bounds=recording.intervals('behavior')-origin
        trials,_=audit_trials(recording)
        edges=np.arange(0,bounds[-1,1],dt);times=(edges[:-1]+edges[1:])/2
        behavior=np.zeros(len(times),bool)
        for a,b in bounds:behavior|=(edges[:-1]>=a)&(edges[1:]<=b)
        outside_cue=behavior.copy();trial_id=np.full(len(times),-1,int);any_trial=np.zeros(len(times),bool)
        valid_trials=trials.loc[trials.usable&trials.animal_response.isin([0,1])].copy()
        for trial in trials.itertuples():
            if np.isfinite(trial.goCue_start_time):
                outside_cue&=(edges[1:]<=trial.goCue_start_time-cfg.cue_exclusion_s)|(edges[:-1]>=trial.goCue_start_time+cfg.cue_exclusion_s)
                during=(times>=trial.goCue_start_time)&(times<trial.stop_time)
                any_trial|=during
                if trial.Index in valid_trials.index:trial_id[during]=trial.Index
        full_support=common_lag_mask(behavior,[lag_bins.min()-half,lag_bins.max()+half])
        old_common=common_lag_mask(outside_cue,[lag_bins.min()-half,lag_bins.max()+half])
        outside=old_common&~any_trial
        masks=[outside,full_support&(trial_id>=0)]
        for side,reward in [(0,1),(0,0),(1,1),(1,0)]:
            ids=valid_trials.index[(valid_trials.animal_response==side)&(valid_trials.rewarded==reward)]
            masks.append(full_support&np.isin(trial_id,ids))
        masks=np.asarray(masks)
        spikes=[];spike_times=[]
        for row in units.source_unit_row:
            values=recording.spikes(int(row))-origin;spike_times.append(values)
            spikes.append(np.diff(np.searchsorted(values,edges,side='left'))/dt)
        spikes=np.asarray(spikes);y=moving_average(spikes,cfg.smooth_bins)
        side_events=[recording.events(side+'_lick')-origin for side in ['left','right']]
        side_counts=np.array([np.histogram(values,edges)[0] for values in side_events])
        lick_counts=side_counts.sum(0);x=moving_average(lick_counts/dt,cfg.smooth_bins)
        speed_t,speed=recording.signal('speed',domain='behavior');speed_t-=origin;speed=np.asarray(speed).ravel()
    starts=np.arange(0,times[-1]-cfg.window_s+dt,cfg.step_s);stops=starts+cfg.window_s
    print(f'Fixed cohort: {len(units)} units; {sum(units.association_group=="pre")} pre / {sum(units.association_group=="post")} post',flush=True)
    full,local=profile_correlations(x,y,masks,times,lag_bins,starts,stops,cfg)
    # Confirm the new reference against the original analysis when the masks coincide.
    with np.load(source/'cache/profiles.npz') as saved:
        if np.array_equal(outside,old_common):
            np.testing.assert_allclose(full[:,0],saved['full'][:,0,selected],atol=1e-7,equal_nan=True)
    support=[]
    for c,name in enumerate(CONDITIONS):
        for window,(a,b) in enumerate(zip(np.r_[0,starts],np.r_[times[-1]+dt,stops])):
            mask=masks[c]&(times>=a)&(times<b)
            count=int(lick_counts[mask].sum());exposure=float(mask.sum()*dt)
            support.append(dict(context=name,window=window-1,start_min=a/60,stop_min=b/60,
                                exposure_s=exposure,lick_contacts=count,trials=len(np.unique(trial_id[mask][trial_id[mask]>=0]))))
            if window>0 and (count<cfg.minimum_licks or exposure<cfg.minimum_exposure_s):local[:,c,window-1]=np.nan
    # Detect boundaries before filtering, so excluded data never create artificial bout starts.
    events=pd.DataFrame(dict(time_s=np.concatenate(side_events),side=np.repeat([0,1],[len(v) for v in side_events]))).sort_values('time_s').reset_index(drop=True)
    events['bout_id']=(events.time_s.diff().fillna(np.inf)>cfg.bout_gap_s).cumsum()-1
    bouts=events.groupby('bout_id').agg(time_s=('time_s','first'),stop_s=('time_s','last'),side=('side','first'),contacts=('side','size')).reset_index()
    bout_rows=[]
    for bout in bouts.itertuples():
        t=bout.time_s;bin_id=int(np.searchsorted(edges,t,side='right')-1)
        if bin_id<0 or bin_id>=len(times) or not full_support[bin_id]:continue
        context='outside' if outside[bin_id] else 'excluded'
        matching=valid_trials.loc[(valid_trials.goCue_start_time<=t)&(valid_trials.stop_time>t)]
        trial_index=-1;choice=-1;reward=-1
        if len(matching)==1:
            tr=matching.iloc[0];trial_index=int(tr.stored_trial_index);choice=int(tr.animal_response);reward=int(tr.rewarded)
            context=('left' if choice==0 else 'right')+('_reward' if reward else '_omission')
        if context=='excluded':continue
        # Exact event-centered bin support must also satisfy the reference exclusion.
        low=t+lags[0]-dt/2-half*dt;high=t+lags[-1]+dt/2+half*dt
        if low<bounds[0,0] or high>bounds[-1,1]:continue
        if context=='outside':
            cues=trials.goCue_start_time.dropna().to_numpy()
            if np.any((low<cues+cfg.cue_exclusion_s)&(high>cues-cfg.cue_exclusion_s)):continue
        speed_mask=(speed_t>=t-1)&(speed_t<t+1)&np.isfinite(speed)
        bout_rows.append(dict(bout_id=int(bout.bout_id),time_s=t,side=int(bout.side),contacts=int(bout.contacts),
                              duration_s=bout.stop_s-t,context=context,trial_index=trial_index,choice=choice,reward=reward,
                              mean_abs_speed=float(np.mean(abs(speed[speed_mask]))) if speed_mask.any() else np.nan))
    bout_table=pd.DataFrame(bout_rows)
    # Only the first new bout in each trial contributes to trial-averaged onset figures.
    bout_table['first_in_trial']=False
    first=bout_table.loc[bout_table.trial_index>=0].drop_duplicates('trial_index').index
    bout_table.loc[first,'first_in_trial']=True
    bout_table=bout_table.loc[bout_table.context.eq('outside')|bout_table.first_in_trial].reset_index(drop=True)
    event_edges=bout_table.time_s.to_numpy()[:,None]+np.arange(lag_bins[0]-half,lag_bins[-1]+half+2)[None]*dt-dt/2
    peri=np.empty((len(bout_table),len(units),len(lags)))
    for u,values in enumerate(spike_times):
        counts=np.diff(np.searchsorted(values,event_edges,side='left'),axis=1)/dt
        peri[:,u]=moving_average(counts,cfg.smooth_bins)[:,half:-half]
    reference=np.flatnonzero(bout_table.context.eq('outside'))
    trial_events=np.flatnonzero(bout_table.first_in_trial)
    pairs=[]
    for r in reference:
        candidates=trial_events[(bout_table.side.to_numpy()[trial_events]==bout_table.side.iloc[r])
                                &(abs(bout_table.time_s.to_numpy()[trial_events]-bout_table.time_s.iloc[r])<=cfg.matching_radius_s)]
        order=candidates[np.argsort(abs(bout_table.time_s.to_numpy()[candidates]-bout_table.time_s.iloc[r]))]
        for target in order[:cfg.matched_bouts_per_reference]:
            pairs.append(dict(reference_event=int(r),trial_event=int(target),time_gap_s=float(bout_table.time_s.iloc[target]-bout_table.time_s.iloc[r]),
                              side=int(bout_table.side.iloc[r])))
    pairs=pd.DataFrame(pairs)
    matched_reference=np.sort(pairs.reference_event.unique())
    matched_trial=np.array([peri[pairs.loc[pairs.reference_event.eq(r),'trial_event']].mean(0) for r in matched_reference])
    matched_outside=peri[matched_reference]
    # Signed whole-window contrast describes timing without requiring a noisy peak per trial.
    early=(lags>=-.9)&(lags<=-.2);late=(lags>=.2)&(lags<=.9)
    contrast=peri[:,:,late].mean(2)-peri[:,:,early].mean(2)
    scale=np.std(y[:,full_support],axis=1)
    standardized=contrast/np.maximum(scale,1e-8)[None]
    group_scores=np.column_stack([standardized[:,units.association_group.eq(g)].mean(1) for g in ['pre','post']])
    bout_table['pre_group_post_minus_pre']=group_scores[:,0]
    bout_table['post_group_post_minus_pre']=group_scores[:,1]
    summaries=[];local_rows=[]
    for u in range(len(units)):
        for c,name in enumerate(CONDITIONS):
            curve=full[1,c,u]
            if not np.isfinite(curve).any():continue
            peak=int(np.nanargmax(abs(curve)))
            original=np.argmin(abs(lags-units.outside_selection_lag_s.iloc[u]))
            summaries.append(dict(unit_index=u,unit_id=units.id.iloc[u],group=units.association_group.iloc[u],context=name,
                                  peak_r=curve[peak],peak_lag_s=lags[peak],r_at_original_lag=curve[original],boundary_peak=abs(lags[peak])==cfg.maximum_lag_s))
            for w in range(len(starts)):
                curve=local[1,c,w,u]
                if not np.isfinite(curve).any():continue
                peak=int(np.nanargmax(abs(curve)))
                local_rows.append(dict(unit_index=u,unit_id=units.id.iloc[u],group=units.association_group.iloc[u],context=name,
                                       center_min=(starts[w]+stops[w])/120,peak_r=curve[peak],peak_lag_s=lags[peak],r_at_original_lag=curve[original]))
    # Correlated fluctuations describe shared activity, not directed or synaptic interactions.
    interaction=[]
    for c,name in enumerate(CONDITIONS):
        ids=np.flatnonzero(masks[c]);values=y[:,ids].copy();block=(times[ids]/cfg.nuisance_block_s).astype(int)
        for b in np.unique(block):
            m=block==b;values[:,m]-=values[:,m].mean(1,keepdims=True)
        values/=np.maximum(values.std(1,keepdims=True),1e-8)
        pre=values[units.association_group.eq('pre')].mean(0);post=values[units.association_group.eq('post')].mean(0)
        interaction.append(dict(context=name,pre_post_group_r=float(np.corrcoef(pre,post)[0,1]),exposure_s=len(ids)*dt))
    output.mkdir(parents=True);(output/'cache').mkdir()
    units.to_csv(output/'selected_units.csv',index=False)
    pd.DataFrame(support).to_csv(output/'context_support.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'unit_context_profiles.csv',index=False)
    pd.DataFrame(local_rows).to_csv(output/'local_context_profiles.csv',index=False)
    bout_table.to_csv(output/'bout_tuning.csv',index=False);pairs.to_csv(output/'matched_bouts.csv',index=False)
    pd.DataFrame(interaction).to_csv(output/'group_cofluctuation.csv',index=False)
    np.savez_compressed(output/'cache/profiles.npz',full=full,local=local,lags=lags,starts=starts,stops=stops,
                        peri=peri,matched_reference=matched_reference,matched_trial=matched_trial,matched_outside=matched_outside,
                        scale=scale,group_scores=group_scores)
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings.update(source_identity=old_settings.source_identity,
                    cohort='Selected only from previous outside-cue full-session adjusted correlations; |r|>=0.15, 0.2<=|peak lag|<=0.9 s; no trial-based reselection',
                    trial_definition='Valid choice trials, cue inclusive to trial end exclusive; waiting is background. Neural lag windows may extend before cue or after trial end.',
                    outside_definition='Outside cue +/-3 s including all smoothing/lag support, and lick anchor outside every cue-to-end trial interval.',
                    correlations='Both-spout lick rate and spike rate, 150-ms centered smoothing; block means removed separately per context in 30-s blocks. Negative lag means neurons lead licks.',
                    bouts='Combined-spout bouts separated by >0.5 s; detected before context masking. First new bout inside each valid trial for trial onset displays; all eligible outside onsets.',
                    matching='Each outside onset gets up to 5 nearest trial onsets on the same spout within +/-5 min; equal weight per outside onset; trial bouts may be reused.',
                    limitations='Exploratory same-data comparison; contextual correlations also include cue/reward/movement effects. Onset-aligned rates are supplementary to rate correlations. No causal connectivity claim.')
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    from src.experiments.tuning.lick_context_tuning_plot import plot
    plot(output,units,full,local,lags,starts,stops,bout_table,peri,matched_reference,matched_outside,matched_trial,scale,group_scores)
    print(pd.DataFrame(support).query('window==-1').to_string(index=False),flush=True)
    print('Onset counts:',bout_table.context.value_counts().to_dict(),flush=True)
    print('Matched references / unique trial bouts:',len(matched_reference),pairs.trial_event.nunique(),flush=True)
    print(pd.DataFrame(interaction).round(3).to_string(index=False),flush=True)
    print('Saved '+str(output),flush=True)
