"""Validate decoded neuron task effects against held-out spikes and split-block fits."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch
from omegaconf import OmegaConf

from src.experiments.reconstruction.task_latent_predictor import (
    FEATURES,residual_targets,sufficient_statistics,fit_model)

EFFECTS = {'choice':0,'reward':1}


def cosine(a,b):
    denominator=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1),denominator,out=np.full_like(denominator,np.nan),where=denominator>1e-12)


def decoded_effects(model,scale,decoder):
    indices=list(EFFECTS.values())
    full=(model['slopes'][:,indices]/scale[None,indices,None]) @ decoder.T
    shared=(model['shared'][indices]/scale[indices,None]) @ decoder.T
    return gaussian_filter1d(full,1,axis=-1),gaussian_filter1d(full-shared[None],1,axis=-1)


def observed_effects(source,trials,units,bundle,decoder,cfg,*,fitting=False):
    n=len(units);d=decoder.shape[0]
    effects=np.full((n,2,d),np.nan)
    diagnostics=[]
    nuisance=bundle['nuisance'];coef=nuisance['coefficients'] @ decoder.T
    for session,unit_rows in units.groupby('session',sort=False).indices.items():
        source_units=pd.read_csv(source/'recordings'/session/'units.csv')
        selected_split=trials.split.ne('test') if fitting else trials.split.eq('test')
        selected=trials.loc[trials.session.eq(session)&selected_split].sort_values('trial_row')
        trial=selected.trial_row.to_numpy()
        x=(selected[FEATURES].to_numpy()-bundle['feature_mean'])/bundle['feature_scale']
        design=np.column_stack([np.ones(len(x)),x])
        conditions=(selected.right_choice.to_numpy()>.0).astype(int)*2+(selected.reward.to_numpy()>.0).astype(int)
        with np.load(source/'cache'/f'{session}.npz') as data:
            counts=data['counts'][trial].astype(float)
            rates=counts.reshape(len(trial),len(source_units),-1,5).sum(-1)/.1
            targets=(rates-data['baseline_hz'][trial,:,None])/data['scale_hz'][None,:,None]
        for unit_index in unit_rows:
            unit=units.iloc[unit_index]
            neuron=int(np.flatnonzero(source_units.id.to_numpy()==unit.unit_id)[0])
            spikes=counts[:,neuron].sum(-1)
            keep=spikes>1
            condition_counts=np.bincount(conditions[keep],minlength=4)
            q=design[keep]
            rank=np.linalg.matrix_rank(q)
            eligible=keep.sum()>=cfg.minimum_test_trials and condition_counts.min()>=cfg.minimum_condition_trials and keep.sum()-rank>=10
            info=dict(neuron_index=unit_index,test_trials=int(keep.sum()),minimum_condition_trials=int(condition_counts.min()),
                      design_rank=rank,residual_df=int(keep.sum()-rank),eligible=eligible)
            if eligible:
                rate=np.log1p(spikes[keep]/3.5)[:,None]
                session_index=nuisance['session_levels'].index(session)
                fitted_nuisance=coef[session_index]+nuisance['spline'].transform(rate) @ coef[len(nuisance['session_levels']):]
                response=targets[keep,neuron]-fitted_nuisance
                inverse=np.linalg.pinv(q,rcond=1e-10)
                coefficients=inverse @ response
                for effect_index,(name,feature_index) in enumerate(EFFECTS.items()):
                    contrast=np.zeros(q.shape[1]);contrast[feature_index+1]=1/bundle['feature_scale'][feature_index]
                    estimable=np.linalg.norm(contrast-contrast @ inverse @ q)<1e-6
                    info[f'{name}_estimable']=estimable
                    if estimable:effects[unit_index,effect_index]=gaussian_filter1d(contrast @ coefficients,1)
            diagnostics.append(info)
    return effects,pd.DataFrame(diagnostics).sort_values('neuron_index').reset_index(drop=True)


def matched_raw_effects(source,frame,neuron,bundle,decoder):
    """Fit the same partial-pooling readout directly to observed responses."""
    target=np.empty((len(frame),decoder.shape[0]),float)
    nuisance=bundle['nuisance'];coef=nuisance['coefficients'] @ decoder.T
    for session,rows in frame.groupby('session',sort=False).indices.items():
        selected=frame.iloc[rows]
        units=pd.read_csv(source/'recordings'/session/'units.csv')
        unit=pd.Index(units.id).get_indexer(selected.unit_id)
        trial=selected.trial_row.to_numpy()
        with np.load(source/'cache'/f'{session}.npz') as data:
            counts=data['counts'][trial,unit].astype(float)
            response=(counts.reshape(len(rows),-1,5).sum(-1)/.1-data['baseline_hz'][trial,unit,None])/data['scale_hz'][unit,None]
        np.testing.assert_allclose(counts.sum(-1)/3.5,selected.firing_rate_hz,rtol=1e-6)
        rate=np.log1p(selected.firing_rate_hz.to_numpy())[:,None]
        target[rows]=response-coef[nuisance['session_levels'].index(session)]-nuisance['spline'].transform(rate) @ coef[len(nuisance['session_levels']):]
    x=(frame[FEATURES].to_numpy()-bundle['feature_mean'])/bundle['feature_scale']
    fit=np.flatnonzero(frame.split.ne('test'))
    stats=sufficient_statistics(x,target,neuron,fit)
    reference=bundle['models']['Shared + neuron-specific']
    model=fit_model(stats,reference['shared_penalty'],reference['neuron_penalty'])
    effects,_=decoded_effects(model,bundle['feature_scale'],np.eye(decoder.shape[0]))
    return effects


def split_stability(original,frame,trials,neuron,decoder,bundle,cfg):
    rng=np.random.default_rng(cfg.seed)
    all_cosines,all_deviations=[],[]
    full_model=bundle['models']['Shared + neuron-specific']
    split_records=[]
    fit_count=frame.split.ne('test').sum()
    for repeat in range(cfg.split_repeats):
        membership={}
        for session,selected in trials.loc[trials.split.ne('test')].groupby('session'):
            blocks=rng.permutation(selected.time_block.unique())
            for i,block in enumerate(blocks):membership[(session,block)]=int(i>=len(blocks)//2)
        pair_half=np.array([membership.get((s,b),-1) for s,b in zip(frame.session,frame.time_block)])
        full_curves,deviation_curves=[],[]
        for half in [0,1]:
            fit=np.flatnonzero(pair_half==half)
            unique=trials.loc[[membership.get((s,b),-1)==half for s,b in zip(trials.session,trials.time_block)],FEATURES].to_numpy()
            mean,scale=unique.mean(0),np.maximum(unique.std(0),1e-8)
            x=(frame[FEATURES].to_numpy()-mean)/scale
            y,_=residual_targets(original,frame,fit)
            stats=sufficient_statistics(x,y,neuron,fit)
            fraction=len(fit)/fit_count
            model=fit_model(stats,full_model['shared_penalty']*fraction,full_model['neuron_penalty']*fraction)
            full,deviation=decoded_effects(model,scale,decoder)
            full_curves.append(full);deviation_curves.append(deviation)
            split_records.append(dict(repeat=repeat,half=half,pairs=len(fit),minimum_pairs_per_neuron=int(stats['counts'].min())))
        all_cosines.append(cosine(full_curves[0],full_curves[1]))
        all_deviations.append(cosine(deviation_curves[0],deviation_curves[1]))
        print(f'Split stability {repeat+1}/{cfg.split_repeats}: median full cosine {np.nanmedian(all_cosines[-1]):.3f}, deviation {np.nanmedian(all_deviations[-1]):.3f}',flush=True)
    return np.stack(all_cosines),np.stack(all_deviations),pd.DataFrame(split_records)


def population_comparisons(units,predicted,observed,output,cfg):
    rows=[]
    times=-.5+(np.arange(predicted.shape[-1])+.5)*.1
    for comparison,field,positive,negative,stratum in [
        ('D1 − D2','cell_type','D1','D2','region'),('CP − ACB','region','CP','ACB','cell_type')]:
        for effect_index,effect in enumerate(EFFECTS):
            eligible=np.isfinite(observed[:,effect_index]).all(-1)
            table=units.loc[eligible]
            for (session,category),members in table.groupby(['session',stratum]):
                a=members.loc[members[field].eq(positive)].index.to_numpy()
                b=members.loc[members[field].eq(negative)].index.to_numpy()
                if min(len(a),len(b))<cfg.minimum_group_neurons:continue
                animal=str(members.animal.iloc[0])
                for source,values in [('Predicted',predicted),('Observed',observed)]:
                    difference=values[a,effect_index].mean(0)-values[b,effect_index].mean(0)
                    rows.append(pd.DataFrame(dict(comparison=comparison,effect=effect,source=source,session=session,
                        animal=animal,stratum=category,n_positive=len(a),n_negative=len(b),time_s=times,difference=difference)))
    matched=pd.concat(rows,ignore_index=True)
    matched.to_csv(output/'matched_population_contrasts.csv',index=False)
    session=matched.groupby(['comparison','effect','source','animal','session','time_s'],as_index=False).difference.mean()
    animal=session.groupby(['comparison','effect','source','animal','time_s'],as_index=False).difference.mean()
    animal.to_csv(output/'animal_population_contrasts.csv',index=False)
    phase=[]
    for name,low,high in [('Early',0,.5),('Middle',.5,1.5),('Late',1.5,3)]:
        selected=animal.loc[animal.time_s.ge(low)&animal.time_s.lt(high)]
        phase.append(selected.groupby(['comparison','effect','source','animal'],as_index=False).difference.mean().assign(window=name))
    pd.concat(phase).to_csv(output/'animal_population_windows.csv',index=False)
    return animal


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=False);(output/'cache').mkdir()
    OmegaConf.save(cfg,output/'config.yaml');torch.set_num_threads(cfg.cpu_threads)
    predictor=source/'latent_residualization/task_latent_predictor'
    bundle=joblib.load(predictor/'checkpoints/task_latent_predictor.joblib')
    units=bundle['neurons'].copy().reset_index(drop=True)
    trials=pd.read_csv(predictor/'trial_features_and_splits.csv')
    metadata=pd.read_csv(source/'latent_residualization/joint_coordinates.csv')
    frame=metadata.merge(trials,on=['session','trial_row','stored_trial_index'],sort=False,validate='many_to_one')
    pairs=pd.read_csv(predictor/'pair_splits.csv')
    pd.testing.assert_frame_equal(frame[['session','unit_id','trial_row']],pairs[['session','unit_id','trial_row']])
    neuron=pairs.neuron_index.to_numpy()
    with np.load(source/'latent_residualization/cache/joint_residuals.npz') as data:original=data['original']
    saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    decoder=saved['model']['decoder.4.weight'].numpy()
    predicted,deviation=decoded_effects(bundle['models']['Shared + neuron-specific'],bundle['feature_scale'],decoder)
    observed,diagnostics=observed_effects(source,trials,units,bundle,decoder,cfg)
    diagnostics.to_csv(output/'observed_effect_eligibility.csv',index=False)
    matched_raw=matched_raw_effects(source,frame,neuron,bundle,decoder)
    raw_fitting,raw_fit_diagnostics=observed_effects(source,trials,units,bundle,decoder,cfg,fitting=True)
    raw_fit_diagnostics.to_csv(output/'fitting_raw_effect_eligibility.csv',index=False)
    print(f'Observed-effect eligibility: {diagnostics.eligible.sum()}/{len(units)} neurons',flush=True)
    stability,deviation_stability,split_records=split_stability(original,frame,trials,neuron,decoder,bundle,cfg)
    split_records.to_csv(output/'split_fit_audit.csv',index=False)
    np.savez_compressed(output/'cache/effect_curves.npz',predicted=predicted,observed=observed,raw_fitting=raw_fitting,matched_raw=matched_raw,
        neuron_deviation=deviation,split_cosines=stability,deviation_split_cosines=deviation_stability)
    records=[]
    for index,effect in enumerate(EFFECTS):
        full_stability=np.nanmedian(stability[:,:,index],axis=0)
        dev_stability=np.nanmedian(deviation_stability[:,:,index],axis=0)
        cos=cosine(predicted[:,index],observed[:,index])
        centered_r=cosine(predicted[:,index]-predicted[:,index].mean(-1,keepdims=True),
                          observed[:,index]-observed[:,index].mean(-1,keepdims=True))
        projection=(predicted[:,index]*observed[:,index]).sum(-1)/np.square(predicted[:,index]).sum(-1)
        table=units.copy().assign(effect=effect,predicted_rms=np.sqrt(np.mean(predicted[:,index]**2,axis=-1)),
            observed_rms=np.sqrt(np.mean(observed[:,index]**2,axis=-1)),observed_cosine=cos,observed_shape_r=centered_r,
            observed_projection_gain=projection,matched_raw_test_cosine=cosine(matched_raw[:,index],observed[:,index]),raw_fitting_test_cosine=cosine(raw_fitting[:,index],observed[:,index]),split_cosine=full_stability,deviation_split_cosine=dev_stability,
            eligible=np.isfinite(observed[:,index]).all(-1))
        table['stable_deviation']=dev_stability>=cfg.stability_threshold
        records.append(table)
    metrics=pd.concat(records,ignore_index=True)
    metrics.to_csv(output/'neuron_effect_metrics.csv',index=False)
    summary=[]
    for effect,table in metrics.groupby('effect',sort=False):
        eligible=table.loc[table.eligible]
        stable=eligible.loc[eligible.stable_deviation]
        summary.append(dict(effect=effect,neurons=len(table),eligible=len(eligible),
            median_full_split_cosine=table.split_cosine.median(),median_deviation_split_cosine=table.deviation_split_cosine.median(),
            stable_deviation_neurons=int(table.stable_deviation.sum()),median_observed_cosine=eligible.observed_cosine.median(),
            median_observed_shape_r=eligible.observed_shape_r.median(),median_matched_raw_test_cosine=eligible.matched_raw_test_cosine.median(),median_raw_fitting_test_cosine=eligible.raw_fitting_test_cosine.median(),fraction_positive_observed_alignment=(eligible.observed_cosine>0).mean(),
            stable_eligible=len(stable),stable_median_observed_cosine=stable.observed_cosine.median(),
            stable_fraction_positive_alignment=(stable.observed_cosine>0).mean()))
    summary=pd.DataFrame(summary);summary.to_csv(output/'validation_summary.csv',index=False)
    populations=population_comparisons(units,predicted,observed,output,cfg)
    from src.experiments.reconstruction.neuron_task_effect_plots import plot
    plot(output,metrics,summary,predicted,observed,populations,diagnostics,cfg)
    (output/'methods.txt').write_text(
        f'Source: {predictor.resolve()}\nNo reconstruction retraining. Validate the saved task predictor using its original blocked test split.\n'
        'Effects: right minus left at balanced reward/omission, and reward minus omission at balanced left/right; all other task covariates held fixed.\n'
        'Predicted curves: neuron-specific task coefficients / training feature scale, projected through final decoder, Gaussian sigma100ms.\n'
        'Observed curves: separate per-neuron ordinary least squares on ALL eligible held-out trials, using the same 12 task features plus intercept.\n'
        'Observed target: 100ms raw spike rate minus cached baseline, divided by cached neuron scale, minus the trained session/rate nuisance fit projected through decoder.\n'
        'This makes observed and latent-derived effects comparable after the original rate/session correction. Curves are normalized response changes, not absolute Hz.\n'
        f'Eligibility: >1 spike/trial (same activity filter); >= {cfg.minimum_test_trials} trials, >= {cfg.minimum_condition_trials} in each choice×outcome condition, >=10 residual degrees of freedom, estimable contrast.\n'
        'Matched raw benchmark fits the same partial-pooling ridge model with the same fitting pairs, features, penalties, and nuisance correction directly to observed responses. No new test-based tuning.\n'
        'Raw fitting/test comparison separately estimates the same spike-based OLS effects on fitting trials and compares with test; a descriptive benchmark, not a formal noise ceiling.\n'
        'Sparse condition coverage and covariate imbalance can make held-out OLS effects noisy; no neuron-level significance declarations.\n'
        f'Stability: {cfg.split_repeats} random disjoint halves of fitting 20-trial blocks, all neurons of a trial together; test blocks excluded.\n'
        'Nuisance correction, feature scaling, shared and neuron-specific coefficients independently refitted in each half. Penalties scaled by data fraction.\n'
        'Compute full-effect cosine and neuron-deviation-from-shared cosine separately; stable deviation screen median cosine>=.5 is descriptive, not a p-value.\n'
        'Examples selected by fitting-block deviation stability and predicted effect magnitude, before inspecting held-out effect agreement.\n'
        'Population contrasts include all eligible neurons, not selected for favorable test agreement. D1-D2 matched within session×region; CP-ACB within session×cell type.\n'
        f'Matched strata require >= {cfg.minimum_group_neurons} neurons per group. Average strata within session, sessions within animal, then animals equally.\n'
        'Plot individual animal contrasts; four animals at most, no independent-neuron population p-values. Both predicted and observed use identical matched neurons.\n'
        'Task readout test only: the frozen reconstruction representation and cached activity scales were originally fit using these recordings.\n')
    print(summary.to_string(index=False),flush=True)
    print(f'Saved: {output}',flush=True)
