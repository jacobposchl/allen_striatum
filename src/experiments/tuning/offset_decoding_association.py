"""Matched-trial offset responses and outcome decoding across December 10 blocks."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from omegaconf import OmegaConf

from .bout_event_peak_timing import peak_timing


def auc_columns(scores, target, minimum):
    valid=np.isfinite(scores)
    positive=valid & (target[:,None]==1)
    n1=positive.sum(0);n0=valid.sum(0)-n1
    ranks=rankdata(scores,axis=0,nan_policy='omit')
    numerator=np.nansum(np.where(positive,ranks,0),axis=0)-n1*(n1+1)/2
    result=np.divide(numerator,n1*n0,out=np.full(scores.shape[1],np.nan),where=(n1>=minimum)&(n0>=minimum))
    return result


def measure(data, partitions, minimum):
    records=[];profiles={}
    for (side,block),(tuning,decoding) in partitions.items():
        curves=[];variances=[];support=[]
        for outcome in [0,1]:
            ids=tuning[data['outcome'][tuning]==outcome]
            known=np.isfinite(data['scores'][ids])
            count=known.sum(0)
            values=data['rates'][ids]*known[...,None]
            mean=np.divide(values.sum(0),count[:,None],out=np.full(values.shape[1:],np.nan),where=count[:,None]>0)
            squares=np.sum(np.where(known[...,None],(data['rates'][ids]-mean)**2,0),axis=0)
            var=np.divide(squares,(count-1)[:,None],out=np.full_like(mean,np.nan),where=count[:,None]>1)
            curves.append(mean);variances.append(var);support.append(count)
        omit,reward=curves
        support=np.array(support)
        usable=(support.min(0)>=minimum)
        a=reward-reward.mean(1,keepdims=True);b=omit-omit.mean(1,keepdims=True)
        denom=np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1))
        shape=1-np.divide(np.sum(a*b,axis=1),denom,out=np.full(len(a),np.nan),where=denom>1e-12)
        difference=np.mean((reward-omit)**2,axis=1)
        noise=np.mean(variances[0]/np.maximum(support[0,:,None],1)+variances[1]/np.maximum(support[1,:,None],1),axis=1)
        separation=difference-noise
        peaks,boundary=peak_timing(np.stack(curves),data['times'])
        # Boundary peaks do not establish a peak lag inside the measured interval.
        peak_gap=np.abs(peaks[1]-peaks[0]);peak_gap[boundary.any(0)]=np.nan
        score=data['scores'][decoding]
        target=data['outcome'][decoding]
        auc=auc_columns(score,target,minimum)
        matched=np.where(np.isfinite(score),data['population'][decoding,None],np.nan)
        population_auc=auc_columns(matched,target,minimum)
        active=np.isfinite(score)
        nr=(active & (target[:,None]==1)).sum(0);no=(active & (target[:,None]==0)).sum(0)
        delta_error=[]
        for outcome in [0,1]:
            ids=decoding[target==outcome]
            delta_error.append(np.mean(data['error_delta'][ids],axis=0) if len(ids) else np.full(len(a),np.nan))
        contribution=.5*(delta_error[0]+delta_error[1])
        contribution[(nr<minimum)|(no<minimum)]=np.nan
        for metric in [shape,separation,peak_gap,auc,population_auc,contribution]:metric[~usable]=np.nan
        event=data['trial_metadata'].iloc[tuning]
        known=np.isfinite(data['scores'][tuning])
        coverage_denominator=known.sum(0)
        fullcoverage=np.divide(known.T @ event.full_offset_window_fraction.to_numpy(),coverage_denominator,
                              out=np.full(len(a),np.nan),where=coverage_denominator>0)
        durations=[]
        for outcome in [0,1]:
            selected=event.rewarded.to_numpy()==outcome
            denominator=known[selected].sum(0)
            durations.append(np.divide(known[selected].T @ event.mean_bout_duration_s.to_numpy()[selected],denominator,
                                       out=np.full(len(a),np.nan),where=denominator>0))
        duration_gap=durations[1]-durations[0]
        for j,unit in data['units'].iterrows():
            records.append(dict(unit_id=int(unit.id),region=unit.brain_region,cell_label=unit.label,
                choice='Left' if side==0 else 'Right',block=block,
                center_minute=data['trial_metadata'].loc[data['folds']==block,'goCue_start_time'].mean()/60,
                tuning_omission_trials=int(support[0,j]),tuning_reward_trials=int(support[1,j]),
                decoding_omission_trials=int(no[j]),decoding_reward_trials=int(nr[j]),
                individual_auc=auc[j],matched_population_auc=population_auc[j],relative_auc=auc[j]-population_auc[j],
                contribution=contribution[j],shape_distance=shape[j],separation_hz2=separation[j],peak_gap_s=peak_gap[j],
                reward_peak_s=peaks[1,j] if usable[j] else np.nan,omission_peak_s=peaks[0,j] if usable[j] else np.nan,
                reward_boundary=bool(boundary[1,j]),omission_boundary=bool(boundary[0,j]),
                log_mean_rate=np.log1p(.5*(reward[j].mean()+omit[j].mean())),
                active_fraction=np.isfinite(data['scores'][tuning,j]).mean() if len(tuning) else np.nan,
                log_min_trials=np.log1p(support[:,j].min()),bout_duration_difference_s=duration_gap[j],
                full_offset_window_fraction=fullcoverage[j]))
        profiles[(side,block)]=np.stack(curves)
    return pd.DataFrame(records),profiles


def association(frame,feature,target,adjust):
    covariates=['log_mean_rate','active_fraction','log_min_trials','bout_duration_difference_s','full_offset_window_fraction'] if adjust else []
    part=frame.dropna(subset=[feature,target]+covariates).copy()
    counts=part.groupby('unit_id').size()
    part=part.loc[part.unit_id.isin(counts[counts>=3].index)]
    if part.empty:return np.nan,0,0,None
    columns=[feature,target]+covariates
    # Standardize within unit to compare changes rather than high-rate vs low-rate units.
    values=part[columns].to_numpy(float)
    groups=pd.factorize(part.unit_id)[0]
    keep=np.ones(len(part),bool)
    for group in np.unique(groups):
        take=groups==group
        mean=values[take].mean(0);scale=values[take].std(0)
        if min(scale[:2])<1e-10:keep[take]=False
        values[take]=(values[take]-mean)/np.where(scale>1e-10,scale,1)
    part=part.loc[keep].copy();values=values[keep]
    if len(part)<10:return np.nan,0,0,None
    if adjust:
        # Alternating projection removes unit and block effects in the unbalanced panel.
        for _ in range(30):
            for keys in [part.unit_id,part.block]:
                ids=pd.factorize(keys)[0]
                count=np.bincount(ids)
                means=np.column_stack([np.bincount(ids,weights=values[:,j])/count for j in range(values.shape[1])])
                values-=means[ids]
        nuisance=values[:,2:]
        values[:,:2]-=nuisance @ np.linalg.lstsq(nuisance,values[:,:2],rcond=None)[0]
    if np.min(np.std(values[:,:2],axis=0))<1e-12:return np.nan,part.unit_id.nunique(),len(part),None
    result=float(np.corrcoef(values[:,:2],rowvar=False)[0,1])
    part['x_residual'],part['y_residual']=values[:,0],values[:,1]
    return result,part.unit_id.nunique(),len(part),part


def run(cfg):
    from .offset_decoding_plots import plot_population,plot_examples
    source,peak,output=Path(cfg.source),Path(cfg.peak_source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    units=pd.read_csv(source/'units.csv');trials=pd.read_csv(source/'trials.csv')
    peak_trials=pd.read_csv(peak/'trials.csv')
    # These cached trial IDs have been verified against the canonical audited December 10 table.
    lookup=pd.Index(peak_trials.trial_index).get_indexer(trials.stored_trial_index)
    if (lookup<0).any():raise ValueError('Missing offset responses for embedding trials')
    expected=np.where(trials.animal_response.eq(0),'left','right')+np.where(trials.rewarded.eq(1),'_reward','_omission')
    np.testing.assert_array_equal(peak_trials.condition.to_numpy()[lookup],expected)
    with np.load(peak/'cache/peak_timing.npz') as saved:
        unit_lookup=pd.Index(saved['unit_ids']).get_indexer(units.id)
        if (unit_lookup<0).any():raise ValueError('Missing response units')
        rates=saved['trial_rate_hz'][lookup][:,unit_lookup,1].astype(float)
        times=saved['offsets_s']
    with np.load(source/'task_decoding/cache/held_out_predictions.npz') as saved:
        np.testing.assert_array_equal(saved['trial_ids'],trials.stored_trial_index)
        rows=saved['point_trial_rows'];cols=pd.Index(units.id).get_indexer(saved['point_unit_ids'])
        ti=list(saved['target_names']).index('current_outcome');mi=list(saved['models']).index('embedding')
        prediction=saved['prediction'][ti,mi].astype(float);folds=saved['outer_fold']+1
    n=len(trials)
    scores=np.full((n,len(units)),np.nan);scores[rows,cols]=prediction
    counts=np.bincount(rows,minlength=n);sums=np.bincount(rows,weights=prediction,minlength=n)
    population=sums/counts
    removed=np.where(np.isfinite(scores),(sums[:,None]-scores)/(counts[:,None]-1),population[:,None])
    outcome=trials.rewarded.to_numpy(float)
    error_delta=(removed-outcome[:,None])**2-((population-outcome)**2)[:,None]
    events=pd.read_csv(peak/'included_bouts.csv').merge(trials[['stored_trial_index','goCue_start_time']],left_on='trial_index',right_on='stored_trial_index',validate='many_to_one')
    events['offset_after_cue_s']=events.offset_s-events.goCue_start_time
    events['offset_inside']=events.offset_after_cue_s.between(-.5,3)
    events['full_inside']=events.offset_after_cue_s.between(0,2.5)
    metadata=events.groupby('stored_trial_index').agg(mean_bout_duration_s=('duration_s','mean'),mean_offset_after_cue_s=('offset_after_cue_s','mean'),
        offset_inside_fraction=('offset_inside','mean'),full_offset_window_fraction=('full_inside','mean'),bouts=('offset_s','size'))
    trials=trials.join(metadata,on='stored_trial_index',validate='one_to_one')
    if trials.full_offset_window_fraction.isna().any():raise ValueError('Missing bout metadata')
    trials['analysis_block']=folds
    trials[['stored_trial_index','animal_response','rewarded','analysis_block','mean_bout_duration_s','mean_offset_after_cue_s','offset_inside_fraction','full_offset_window_fraction','bouts']].to_csv(output/'trial_alignment.csv',index=False)
    data=dict(rates=rates,times=times,scores=scores,population=population,error_delta=error_delta,outcome=outcome,folds=folds,units=units,trial_metadata=trials)
    partitions={}
    for side in [0,1]:
        for block in range(1,6):
            ids=np.flatnonzero(trials.animal_response.eq(side)&(folds==block))
            if min(np.sum(outcome[ids]==0),np.sum(outcome[ids]==1))>=int(cfg.minimum_trials):partitions[(side,block)]=(ids,ids)
    metrics,profiles=measure(data,partitions,int(cfg.minimum_trials))
    metrics.to_csv(output/'neuron_block_metrics.csv',index=False)
    contrasts=[('shape_distance','individual_auc'),('separation_hz2','individual_auc'),('peak_gap_s','individual_auc'),
               ('separation_hz2','relative_auc'),('separation_hz2','contribution')]
    observed=[]
    for side in ['Left','Right']:
        part=metrics.loc[metrics.choice.eq(side)]
        for feature,target in contrasts:
            for adjusted in [False,True]:
                r,nu,nobs,_=association(part,feature,target,adjusted)
                observed.append(dict(choice=side,feature=feature,target=target,adjusted=adjusted,r=r,neurons=nu,observations=nobs))
    result=pd.DataFrame(observed)
    print('Matched responses and decoding; estimating trial-resampling uncertainty.',flush=True)
    boot=[];example_boot=[]
    rng=np.random.default_rng(int(cfg.seed))
    for repeat in range(int(cfg.bootstrap_repeats)):
        sampled={}
        for key,(ids,_) in partitions.items():
            chunks=[]
            for value in [0,1]:
                selected=ids[outcome[ids]==value];block=int(cfg.resample_block_trials)
                starts=rng.integers(len(selected),size=int(np.ceil(len(selected)/block)))
                chunks.extend(selected[((starts[:,None]+np.arange(block))%len(selected)).ravel()[:len(selected)]])
            chosen=np.asarray(chunks,int);sampled[key]=(chosen,chosen)
        sample,_=measure(data,sampled,int(cfg.minimum_trials))
        example_boot.append(sample.loc[sample.unit_id.isin(list(cfg.examples)),['unit_id','choice','block','reward_peak_s','omission_peak_s','separation_hz2','individual_auc']].assign(repeat=repeat))
        for row in result.itertuples():
            value,*_=association(sample.loc[sample.choice.eq(row.choice)],row.feature,row.target,row.adjusted)
            boot.append(dict(repeat=repeat,choice=row.choice,feature=row.feature,target=row.target,adjusted=row.adjusted,r=value))
        if (repeat+1)%50==0:print(f'Bootstrap {repeat+1}/{cfg.bootstrap_repeats}',flush=True)
    boots=pd.DataFrame(boot)
    for idx,row in result.iterrows():
        values=boots.loc[boots.choice.eq(row.choice)&boots.feature.eq(row.feature)&boots.target.eq(row.target)&boots.adjusted.eq(row.adjusted),'r']
        result.loc[idx,['ci_low','ci_high']]=np.nanquantile(values,[.025,.975])
    result.to_csv(output/'associations.csv',index=False)
    print('Checking disjoint tuning and decoding trial subsets.',flush=True)
    split_results=[]
    for repeat in range(int(cfg.disjoint_repeats)):
        half_sets=[{},{}]
        for key,(ids,_) in partitions.items():
            a=[];b=[]
            for value in [0,1]:
                selected=rng.permutation(ids[outcome[ids]==value]);cut=len(selected)//2
                a.extend(selected[:cut]);b.extend(selected[cut:])
            half_sets[0][key]=(np.array(a,int),np.array(b,int))
            half_sets[1][key]=(np.array(b,int),np.array(a,int))
        for orientation,parts in enumerate(half_sets):
            sample,_=measure(data,parts,int(cfg.minimum_trials))
            for side in ['Left','Right']:
                for feature,target in contrasts:
                    r,nu,nobs,_=association(sample.loc[sample.choice.eq(side)],feature,target,True)
                    split_results.append(dict(repeat=repeat,orientation=orientation,choice=side,feature=feature,target=target,r=r,neurons=nu,observations=nobs))
    splits=pd.DataFrame(split_results);splits.to_csv(output/'disjoint_trial_associations.csv',index=False)
    example_samples=pd.concat(example_boot)
    plot_population(metrics,result,splits,output,association)
    plot_examples(metrics,profiles,data,example_samples,cfg.examples,output)
    coverage=trials.groupby(['analysis_block','animal_response','rewarded']).agg(trials=('stored_trial_index','size'),
        mean_duration_s=('mean_bout_duration_s','mean'),mean_offset_after_cue_s=('mean_offset_after_cue_s','mean'),
        offset_inside_fraction=('offset_inside_fraction','mean'),full_window_fraction=('full_offset_window_fraction','mean'))
    coverage.to_csv(output/'offset_window_coverage.csv')
    OmegaConf.save(cfg,output/'config.yaml')
    (output/'methods.txt').write_text(
        'December 10: exact 522-trial, 318-unit match between bout-response cache and nested held-out embedding predictions.\n'
        'Offset responses: existing 100-ms bins, Gaussian sigma 100 ms, -0.5 to +0.5 s; all eligible bouts averaged within trial.\n'
        'For each unit/block/choice use only trials with active cue-window embeddings, separately averaging reward and omission. Minimum 5 trials per outcome.\n'
        'Shape distance = 1 minus Pearson correlation between condition-average temporal curves.\n'
        'Noise-corrected response separation = mean squared curve difference minus mean(var_reward/n_reward + var_omission/n_omission); units Hz². Negative estimates allowed.\n'
        'Peak separation = absolute lag difference; boundary peaks excluded from this association but marked in example plots.\n'
        'Individual AUC uses shared held-out decoder score; relative AUC subtracts population AUC on exactly matching active trials.\n'
        'Contribution is outcome-balanced MSE increase when score removed from population mean, with inactive trials unchanged.\n'
        'Association requires >=3 valid blocks per unit; x/y standardized within unit. Adjusted association removes unit and block effects, log mean firing, active fraction, log trial support, duration contrast, and full-window fraction on unit-matched trials.\n'
        'Choice-block-level shared behavioral changes are absorbed by block effects; within-block trial-level behavior is not fully controlled.\n'
        '95% intervals: 200 within-choice/block/outcome circular resamples of 5 chronological condition trials, all neurons resampled jointly. Conditional on fitted decoders and observed blocks.\n'
        'Disjoint sensitivity: 10 stratified random splits, both orientations; tuning and AUC measured on disjoint trials, minimum 5 per outcome in each. Near-neighbor temporal dependence can remain.\n'
        'Examples 159,136,132,386 selected from prior research discussion, not from strongest associations.\n'
        'Exploratory multiple comparisons, no causal claims. Different held-out blocks use different decoders; unit embeddings have population context.\n')
    print(result.loc[result.adjusted].round(4).to_string(index=False))
    print(splits.groupby(['choice','feature','target']).r.agg(['median','min','max']).round(4).to_string())
    print(output,flush=True)
