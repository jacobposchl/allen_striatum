"""Fixed-decoder rolling trajectories with independent held-out-set screening."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from omegaconf import OmegaConf

from src.data.recording import Recording
from .bout_outcome_transfer import load_cache
from .bout_embedding_decoding import ridge_grid,far_from
from .bout_event_peak_timing import peak_timing
from .offset_decoding_association import auc_columns

FEATURES=['reward_peak_s','omission_peak_s','reward_balance','omission_balance','shape_separation','rate_separation']


def load_responses(cfg,trials,units,output):
    cache=output/'cache/first_bout_rates.npz'
    dt=float(cfg.bin_size_s);sigma=float(cfg.smooth_sigma_s)
    margin=np.ceil(4*sigma/dt)*dt
    edges=np.arange(cfg.offset_start_s-margin,cfg.offset_stop_s+margin+dt/2,dt)
    times=(edges[:-1]+edges[1:])/2
    use=(times>=cfg.offset_start_s)&(times<cfg.offset_stop_s)
    if cache.exists():
        with np.load(cache) as c:
            np.testing.assert_array_equal(c['trial_ids'],trials.stored_trial_index)
            np.testing.assert_array_equal(c['unit_ids'],units.id)
            np.testing.assert_allclose(c['offset_s'],trials.first_offset_s)
            np.testing.assert_allclose(c['times_s'],times[use])
            if float(c['sigma_s'])!=sigma:raise ValueError('Cache smoothing mismatch')
            return c['rates'],c['times_s']
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        bounds=rec.intervals('behavior')-origin
        offsets=trials.first_offset_s.to_numpy()
        coverage=np.zeros(len(trials),bool)
        for a,b in bounds:coverage|=(offsets+edges[0]>=a)&(offsets+edges[-1]<=b)
        if not coverage.all():raise ValueError('Insufficient padded offset coverage')
        np.testing.assert_array_equal(rec.units.iloc[units.source_unit_row].id,units.id)
        rates=np.empty((len(trials),len(units),use.sum()),np.float32)
        event_edges=offsets[:,None]+edges
        for j,unit in units.iterrows():
            spikes=rec.spikes(int(unit.source_unit_row))-origin
            counts=np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            rates[:,j]=gaussian_filter1d(counts/dt,sigma/dt,axis=1,mode='constant',truncate=4)[:,use]
    np.savez_compressed(cache,rates=rates,times_s=times[use],trial_ids=trials.stored_trial_index.to_numpy(),
                        unit_ids=units.id.to_numpy(),offset_s=offsets,sigma_s=sigma)
    return rates,times[use]


def distance_correlation(x,y):
    a=cdist(x,x);b=cdist(y[:,None],y[:,None])
    a=a-a.mean(0)-a.mean(1)[:,None]+a.mean()
    b=b-b.mean(0)-b.mean(1)[:,None]+b.mean()
    denominator=np.sqrt(np.mean(a*a)*np.mean(b*b))
    return float(np.sqrt(max(0,np.mean(a*b))/denominator)) if denominator>1e-12 else np.nan


def run(cfg):
    from .continuous_offset_plots import plot_screen,plot_example
    source,output=Path(cfg.source),Path(cfg.output)
    (output/'cache').mkdir(exist_ok=True)
    trial_table,units,rows,unit_rows,x=load_cache(source)
    behavior=pd.read_csv(output/'behavior_audit/first_bout_trials.csv')
    np.testing.assert_array_equal(behavior.stored_trial_index,trial_table.stored_trial_index)
    if not behavior.first_confirmed.all():raise ValueError('Unconfirmed first bout offset')
    rates,times=load_responses(cfg,behavior,units,output)
    n=len(behavior);target=behavior.rewarded.to_numpy(float);ranks=np.arange(n)
    counts=np.bincount(rows,minlength=n);weights=1/counts[rows]
    alphas=list(OmegaConf.load(source/'task_decoding/config.yaml').alphas)
    active=np.zeros((n,len(units)),bool);active[rows,unit_rows]=True
    all_metrics=[];all_profiles={};selections=[];decoder_performance=[]
    for phase_index,phase in enumerate(cfg.split_phases):
        chunk=((ranks+int(phase))//int(cfg.split_chunk_trials))%2
        for parity in [0,1]:
            split=2*phase_index+parity
            test=chunk==parity
            train=~test & far_from(ranks,test,int(cfg.purge_trials))
            if train.sum()<50:raise ValueError('Too little fixed-decoder training support')
            errors=np.zeros(len(alphas))
            for ids in np.array_split(np.flatnonzero(train),3):
                validation=np.zeros(n,bool);validation[ids]=True
                inner=train & ~validation & far_from(ranks,validation,int(cfg.purge_trials))
                if inner.sum()<20:raise ValueError('Too few inner training trials')
                predicted=ridge_grid(x,target[rows],weights,inner[rows],validation[rows],alphas)
                errors+=np.sum(weights[validation[rows],None]*(predicted-target[rows[validation[rows]],None])**2,axis=0)
            alpha=float(alphas[int(np.argmin(errors))])
            prediction,params=ridge_grid(x,target[rows],weights,train[rows],test[rows],[alpha],return_parameters=True)
            prediction=prediction[:,0]
            scores=np.full((n,len(units)),np.nan)
            scores[rows[test[rows]],unit_rows[test[rows]]]=prediction
            population=np.divide(np.nansum(scores,axis=1),np.isfinite(scores).sum(1),out=np.full(n,np.nan),where=test)
            selections.append(dict(split=split,phase=int(phase),test_parity=parity,train_trials=int(train.sum()),test_trials=int(test.sum()),alpha=alpha))
            np.savez_compressed(output/'cache'/f'fixed_decoder_split{split}.npz',direction=params['direction'][:,0],intercept=params['intercept'][0],
                                test=test,train=train,trial_ids=behavior.stored_trial_index.to_numpy(),scores=scores)
            for side,label in [(0,'Left'),(1,'Right')]:
                ids=np.flatnonzero(test & behavior.animal_response.eq(side).to_numpy())
                whole_auc=auc_columns(population[ids,None],target[ids],5)[0]
                decoder_performance.append(dict(split=split,choice=label,trials=len(ids),population_auc=whole_auc))
                width=int(cfg.rolling_test_trials)
                stops=list(range(width,len(ids)+1,int(cfg.window_stride)))
                if len(ids)>=width and (not stops or stops[-1]!=len(ids)):stops.append(len(ids))
                for window,stop in enumerate(stops):
                    selected=ids[stop-width:stop]
                    if min(np.sum(target[selected]==0),np.sum(target[selected]==1))<cfg.minimum_outcome_trials:continue
                    curve=[];support=[];durations=[]
                    for outcome in [0,1]:
                        chosen=selected[target[selected]==outcome];known=active[chosen]
                        count=known.sum(0);support.append(count)
                        mean=np.divide(np.sum(rates[chosen]*known[...,None],axis=0),count[:,None],
                            out=np.full(rates.shape[1:],np.nan),where=count[:,None]>0)
                        curve.append(mean)
                        durations.append(np.divide(known.T @ behavior.first_duration_s.to_numpy()[chosen],count,
                            out=np.full(len(units),np.nan),where=count>0))
                    curve=np.array(curve);support=np.array(support)
                    valid=support.min(0)>=int(cfg.minimum_outcome_trials)
                    peaks,boundary=peak_timing(curve,times)
                    peaks[boundary]=np.nan
                    post=curve[:,:,times>=0].mean(2);pre=curve[:,:,times<0].mean(2)
                    balance=np.divide(post-pre,post+pre,out=np.full_like(post,np.nan),where=post+pre>1e-9)
                    centered=curve-curve.mean(2,keepdims=True)
                    denom=np.sqrt(np.sum(centered[0]**2,axis=1)*np.sum(centered[1]**2,axis=1))
                    separation=1-np.divide(np.sum(centered[0]*centered[1],axis=1),denom,out=np.full(len(units),np.nan),where=denom>1e-10)
                    rate_difference=curve[1].mean(1)-curve[0].mean(1)
                    auc=auc_columns(scores[selected],target[selected],int(cfg.minimum_outcome_trials))
                    matched=np.where(active[selected],population[selected,None],np.nan)
                    pop_auc=auc_columns(matched,target[selected],int(cfg.minimum_outcome_trials))
                    mean_time=behavior.goCue_start_time.iloc[selected].mean()/60
                    for j,unit in units.iterrows():
                        if not valid[j]:continue
                        record=dict(split=split,choice=label,window=window,unit_id=int(unit.id),region=unit.brain_region,cell_label=unit.label,
                            center_minute=mean_time,first_minute=behavior.goCue_start_time.iloc[selected[0]]/60,last_minute=behavior.goCue_start_time.iloc[selected[-1]]/60,
                            reward_trials=int(support[1,j]),omission_trials=int(support[0,j]),individual_auc=auc[j],population_auc=pop_auc[j],relative_auc=auc[j]-pop_auc[j],
                            reward_peak_s=peaks[1,j],omission_peak_s=peaks[0,j],reward_balance=balance[1,j],omission_balance=balance[0,j],
                            shape_separation=separation[j],rate_separation=rate_difference[j],reward_duration_s=durations[1][j],omission_duration_s=durations[0][j])
                        all_metrics.append(record)
                    all_profiles[(split,label,window)]=(mean_time,curve,np.array(durations))
            print(f'Fixed decoder {split}: {train.sum()} training, {test.sum()} test trials; alpha={alpha:g}.',flush=True)
    metrics=pd.DataFrame(all_metrics)
    metrics.to_csv(output/'rolling_metrics.csv',index=False)
    pd.DataFrame(selections).to_csv(output/'fixed_decoder_training.csv',index=False)
    pd.DataFrame(decoder_performance).to_csv(output/'fixed_decoder_performance.csv',index=False)
    associations=[]
    for (split,side,unit),group in metrics.groupby(['split','choice','unit_id']):
        for feature in FEATURES:
            g=group.dropna(subset=[feature,'individual_auc'])
            r=relative=np.nan
            if len(g)>=int(cfg.minimum_windows) and g[feature].nunique()>2 and g.individual_auc.nunique()>2:
                r=float(spearmanr(g[feature],g.individual_auc).statistic)
                relative=float(spearmanr(g[feature],g.relative_auc).statistic) if g.relative_auc.nunique()>2 else np.nan
            associations.append(dict(split=split,choice=side,unit_id=unit,feature=feature,windows=len(g),r=r,relative_r=relative))
        # A sign-free descriptive screen for nonlinear relationships with the whole response curve.
        vectors=[];ys=[]
        j=int(np.flatnonzero(units.id.to_numpy()==unit)[0])
        for row in group.itertuples():
            value=all_profiles[(split,side,row.window)][1][:,j].ravel()
            if np.isfinite(value).all() and np.isfinite(row.individual_auc):vectors.append(value);ys.append(row.individual_auc)
        dcor=distance_correlation(np.array(vectors),np.array(ys)) if len(vectors)>=cfg.minimum_windows else np.nan
        associations.append(dict(split=split,choice=side,unit_id=unit,feature='whole_curve_distance',windows=len(vectors),r=dcor,relative_r=np.nan))
    associations=pd.DataFrame(associations)
    associations.to_csv(output/'trajectory_associations.csv',index=False)
    candidates=[]
    for (side,unit),group in associations.groupby(['choice','unit_id']):
        discovery=group.loc[group.split.eq(0)&group.feature.isin(FEATURES)].dropna(subset=['r'])
        if discovery.empty:continue
        best=discovery.loc[discovery.r.abs().idxmax()]
        matches=group.loc[group.feature.eq(best.feature)].set_index('split').reindex(range(4))
        correlations=matches.r.to_numpy()
        validated=np.isfinite(correlations[1]) and np.sign(correlations[0])==np.sign(correlations[1]) and min(abs(correlations[0]),abs(correlations[1]))>=cfg.replication_threshold
        stable=np.isfinite(correlations).all() and np.all(np.sign(correlations)==np.sign(correlations[0])) and np.min(np.abs(correlations))>=cfg.replication_threshold
        candidates.append(dict(choice=side,unit_id=unit,feature=best.feature,discovery_r=correlations[0],validation_r=correlations[1],
            phase2_r=correlations[2],phase2_complement_r=correlations[3],validation_relative_r=matches.loc[1,'relative_r'],
            replicated=validated,stable_all_four=stable,direction='positive' if best.r>0 else 'negative',
            minimum_abs_r=np.nanmin(abs(correlations))))
    candidates=pd.DataFrame(candidates).sort_values(['stable_all_four','replicated','minimum_abs_r'],ascending=False)
    candidates.to_csv(output/'candidate_screen.csv',index=False)
    plot_screen(candidates,metrics,output,int(cfg.rolling_test_trials))
    examples={(int(u),side) for u in cfg.examples for side in ['Left','Right']}
    for side in ['Left','Right']:
        for sign in ['positive','negative']:
            selected=candidates.loc[candidates.choice.eq(side)&candidates.direction.eq(sign)&candidates.replicated].head(1)
            examples.update((int(r.unit_id),side) for r in selected.itertuples())
    for unit,side in sorted(examples):plot_example(unit,side,metrics,all_profiles,units,times,candidates,output,int(cfg.rolling_test_trials))
    OmegaConf.save(cfg,output/'config.yaml')
    (output/'methods.txt').write_text(
        'Behavior-audited first post-cue bout only; no averaging of additional bouts. Offset last lick before >0.5 s pause.\n'
        'Raw spikes rebinned at 50 ms and Gaussian sigma 50 ms over ±1 s around first-bout offset, with padded convolution.\n'
        'Four fixed shared ridge outcome decoders: alternating 20-trial test/training chunks at phases 0 and 10; complementary parities.\n'
        'Five eligible-trial gaps purge training observations around held-out test chunks; three purged inner chronological partitions select alpha.\n'
        'Each decoder is constant across recording time and never trained on its own evaluated trials. No encoder retraining.\n'
        f'Rolling windows of {cfg.rolling_test_trials} held-out trials of a choice, step {cfg.window_stride}; active embeddings only, at least five reward/five omission trials per neuron.\n'
        'Window widths in real time vary and are saved. Overlap creates dependent estimates, not additional independent observations.\n'
        'Features: signed reward/omission peak lag (boundary maxima excluded), normalized post-minus-pre firing balance per outcome, reward–omission shape distance, mean-rate difference.\n'
        'Whole-curve distance correlation is a sign-free descriptive nonlinear screen, not a significance test.\n'
        'Neuron feature selected by largest |Spearman r| in discovery split0; evaluated unchanged on disjoint split1 test trials.\n'
        'Exploratory replication rule: same sign and |r|>=0.5 in both; stable flag additionally requires all four splits. No p-values or significant-neuron claims.\n'
        'Complementary test sets are disjoint but fitted decoders use complementary training observations; phase-shifted splits overlap. Not fully independent experiments.\n'
        'Relative correlation uses neuron AUC minus population AUC on matching trials, to reveal shared population trends.\n'
        'Both response and score estimated on the same local test trials within a split; replication reduces but does not eliminate sampling/behavioral confounds.\n'
        'First-bout onset shown at negative duration; an offset-aligned feature can reflect onset/reward-related activity.\n'
        'All plots and groups exploratory; neurons carry population-contextual embeddings, and local rankings do not establish causal or isolated-neuron encoding.\n')
    print(pd.DataFrame(decoder_performance).round(3).to_string(index=False))
    print(candidates.groupby(['choice','direction']).agg(screened=('unit_id','size'),replicated=('replicated','sum'),stable=('stable_all_four','sum')).to_string())
    print(candidates.head(12).round(3).to_string(index=False))
