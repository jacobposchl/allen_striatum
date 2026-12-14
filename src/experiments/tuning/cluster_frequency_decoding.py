"""Cross-validated reward-history and next-choice decoding from cluster phase fractions."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, log_loss, roc_auc_score, brier_score_loss

from .cluster_frequency_features import prepare, fit_clusters, cluster_features


MODEL_LABELS={'training_mean':'Past training mean','behavior':'Behavior/context',
              'coverage_control':'Behavior + coverage','neural':'Cluster frequencies',
              'combined':'Behavior + clusters','combined_changes':'Behavior + clusters + changes'}


def metrics(target,y,p,current):
    if target=='reward_history':
        correlation=np.corrcoef(y,p)[0,1] if np.std(p)>0 else np.nan
        return dict(mse=mean_squared_error(y,p),r2=r2_score(y,p),correlation=correlation)
    switches=(y!=current).astype(int)
    p_switch=np.where(current==1,1-p,p)
    return dict(log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),
                auc=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
                accuracy=np.mean((p>=.5)==y),
                switch_auc=roc_auc_score(switches,p_switch) if len(np.unique(switches))>1 else np.nan)


def losses(target,y,p):
    if target=='reward_history':return (y-p)**2
    p=np.clip(p,1e-9,1-1e-9)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))


def bootstrap_indices(folds,block_length,repeats,rng):
    """Resample paired contiguous loss blocks within each fixed outer test fold."""
    pieces=[]
    for fold in np.unique(folds):
        positions=np.flatnonzero(folds==fold)
        n=len(positions);width=min(block_length,n)
        starts=rng.integers(0,n-width+1,size=(repeats,int(np.ceil(n/width))))
        local=(starts[...,None]+np.arange(width)).reshape(repeats,-1)[:,:n]
        pieces.append(positions[local])
    return np.concatenate(pieces,axis=1)


def training_mask(frame,test_block,mode):
    """Exclude rows whose behavioral or neural footprints touch the held-out block."""
    held=frame.iloc[test_block]
    first=int(held.feature_first_trial.min())
    last=int(held.next_trial_index.max())
    start=float(held.footprint_start_s.min())
    stop=float(held[['feature_available_s','next_cue_s']].max().max())
    before=(frame.next_trial_index<first)&(frame.feature_available_s<start)
    after=(frame.feature_first_trial>last)&(frame.footprint_start_s>stop)
    allowed=before if mode=='forward' else before|after
    train=allowed & frame.timing_eligible
    assert not train.iloc[test_block].any()
    assert (before|after)[train].all()
    return train


def run(config_path):
    from .cluster_frequency_decoding_plot import plot
    cfg=OmegaConf.load(config_path)
    output=Path(cfg.output);output.mkdir(parents=True,exist_ok=True)
    frame,states,ids,events,base=prepare(cfg)
    mode=cfg.get('cv_mode','forward')
    if mode not in ('forward','blocked_kfold'):
        raise ValueError('cv_mode must be forward or blocked_kfold.')
    if mode=='blocked_kfold':
        if not 2<=int(cfg.folds)<=len(frame):
            raise ValueError('folds must be between 2 and the source trial count.')
        blocks=np.array_split(np.arange(len(frame)),int(cfg.folds))
        cv_description=f'{len(blocks)}-fold blocked CV · Overlapping histories purged'
        split_methods=(f'{len(blocks)} contiguous test folds partition all source rows. Train on the other '
            'blocks, before and after the held-out block, after excluding every training row whose '
            'behavioral/target trial footprint or neural input overlaps the held-out footprint. '
            'No transitions cross missing trials or held-out gaps during clustering. '
            'This estimates within-session generalization, not strictly forward forecasting. ')
    else:
        blocks=np.array_split(np.arange(cfg.initial_training_trials,len(frame)),cfg.test_blocks)
        cv_description=f'{len(blocks)} forward test blocks · Earlier training trials only'
        split_methods=(f'Initial {cfg.initial_training_trials} source rows training only, then '
            f'{len(blocks)} expanding forward test blocks. Train only on earlier eligible timing '
            'trials after purging overlapping behavioral/target and neural footprints. ')
    target_fields={'reward_history':'reward_history','next_choice':'next_right'}
    eligibility={'reward_history':'reward_history_eligible','next_choice':'next_choice_eligible'}
    predictions=[];fold_records=[];cluster_records=[];feature_records=[];coefficient_records=[];audits=[]
    rng=np.random.default_rng(cfg.seed)
    for fold,test_block in enumerate(blocks,start=1):
        first=int(frame.iloc[test_block].feature_first_trial.min())
        clock_start=float(frame.iloc[test_block].footprint_start_s.min())
        train=training_mask(frame,test_block,mode)
        selected,labels,coverage,info=fit_clusters(states,frame.trial_index,train,cfg)
        features,frequency_fields,coverage_fields,delta_fields=cluster_features(
            states,selected,labels,events,frame.delta_available)
        # Verify discovery cannot see any state outside its training set.
        perturbed=states.copy();perturbed[:,~train,:]=-1
        check_selected,check_labels,_,_=fit_clusters(perturbed,frame.trial_index,train,cfg)
        np.testing.assert_array_equal(check_selected,selected)
        np.testing.assert_array_equal(check_labels,labels)
        # Verify current and change features use no subsequent-trial values.
        cutoff=int(test_block[len(test_block)//2])
        changed=states.copy();changed[:,cutoff+1:,:]=2
        check_features,_,_,_=cluster_features(changed,selected,labels,events,frame.delta_available)
        np.testing.assert_allclose(features.iloc[:cutoff+1],check_features.iloc[:cutoff+1],equal_nan=True)
        selected_labels=np.zeros(len(ids),dtype=int);selected_labels[selected]=labels
        for unit,unit_id in enumerate(ids):
            cluster_records.append(dict(fold=fold,unit_id=unit_id,cluster=selected_labels[unit],
                onset_training_coverage=coverage[unit,0],offset_training_coverage=coverage[unit,1]))
        audits.append(dict(fold=fold,cv_mode=mode,training_rows=int(train.sum()),
            training_rows_before=int((train & (frame.index<test_block[0])).sum()),
            training_rows_after=int((train & (frame.index>test_block[-1])).sum()),
            purged_or_ineligible_rows=int(len(frame)-len(test_block)-train.sum()),
            first_test_trial=int(frame.iloc[test_block].trial_index.min()),
            first_test_constituent_trial=first,earliest_test_input_s=clock_start,
            last_training_target_trial=int(frame.loc[train,'next_trial_index'].max()),
            last_training_neural_time_s=float(frame.loc[train,'feature_available_s'].max()),
            cluster_sizes=';'.join(f'{g}:{sum(labels==g)}' for g in sorted(np.unique(labels))),**info))
        for target,target_field in target_fields.items():
            train_mask=train & frame[eligibility[target]]
            test=test_block[frame.iloc[test_block][eligibility[target]].to_numpy()]
            if len(test)==0 or train_mask.sum()<100:
                raise ValueError('Insufficient training or test observations.')
            assert not train_mask.iloc[test_block].any()
            X=pd.concat([frame[list(dict.fromkeys(base[target]+['choice_lag1','reward_lag1']))],features],axis=1)
            designs={'training_mean':[], 'behavior':base[target],
                     'coverage_control':base[target]+coverage_fields,
                     'neural':frequency_fields,'combined':base[target]+frequency_fields,
                     'combined_changes':base[target]+frequency_fields+delta_fields,
                     'neural_changes':frequency_fields+delta_fields,
                     'coverage_changes':base[target]+coverage_fields+['delta_'+field for field in coverage_fields]}
            if target=='reward_history':
                last_reward=base[target]+['choice_lag1','reward_lag1']
                designs['last_reward_control']=last_reward
                designs['last_reward_plus_clusters']=last_reward+frequency_fields+delta_fields
            y_train=frame.loc[train_mask,target_field].to_numpy()
            y=frame.loc[test,target_field].to_numpy()
            if target=='next_choice' and len(np.unique(y_train))!=2:
                raise ValueError('Next-choice training requires both choices.')
            for setting,regularization in cfg.regularization.items():
                for model,fields in designs.items():
                    if model=='training_mean':
                        p=np.full(len(test),y_train.mean())
                    else:
                        estimator=(Ridge(alpha=float(regularization.ridge_alpha)) if target=='reward_history'
                            else LogisticRegression(C=float(regularization.logistic_c),max_iter=3000,solver='lbfgs'))
                        fitted=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),estimator)
                        fitted.fit(X.loc[train_mask,fields],y_train)
                        p=(fitted.predict(X.loc[test,fields]) if target=='reward_history'
                           else fitted.predict_proba(X.loc[test,fields])[:,1])
                        p=np.clip(p,0,1)
                        if setting=='primary':
                            coefficient_records.extend(dict(target=target,fold=fold,model=model,feature=field,
                                coefficient=float(value)) for field,value in zip(fields,np.ravel(fitted[-1].coef_)))
                    assert np.isfinite(p).all()
                    current=frame.loc[test,'current_choice'].to_numpy()
                    fold_records.append(dict(target=target,setting=setting,model=model,fold=fold,
                        training_trials=int(train_mask.sum()),test_trials=len(test),
                        first_test_trial=int(frame.loc[test,'trial_index'].min()),
                        last_test_trial=int(frame.loc[test,'trial_index'].max()),
                        **metrics(target,y,p,current)))
                    predictions.extend(dict(target=target,setting=setting,model=model,fold=fold,
                        trial_index=int(frame.loc[index,'trial_index']),next_trial_index=int(frame.loc[index,'next_trial_index']),
                        recording_minute=float(frame.loc[index,'recording_minute']),current_choice=int(frame.loc[index,'current_choice']),
                        current_reward=int(frame.loc[index,'current_reward']),condition=frame.loc[index,'condition'],
                        observed=float(actual),prediction=float(predicted))
                        for index,actual,predicted in zip(test,y,p))
            saved=features.loc[test].copy()
            saved.insert(0,'trial_index',frame.loc[test,'trial_index'].to_numpy())
            saved.insert(0,'fold',fold);saved.insert(0,'target',target)
            feature_records.append(saved)
        print(f'Fold {fold}/{len(blocks)}: {train.sum()} training timing trials, {len(selected)} supported neurons, '
              f'cluster sizes {np.bincount(labels)[1:].tolist()}; leakage checks passed.',flush=True)
    prediction_table=pd.DataFrame(predictions)
    summaries=[]
    for target in target_fields:
        example=prediction_table[(prediction_table.target==target)&(prediction_table.setting=='primary')&
                                 (prediction_table.model=='behavior')].sort_values('trial_index')
        sampled=bootstrap_indices(example.fold.to_numpy(),cfg.bootstrap_block_trials,cfg.bootstrap_repeats,rng)
        for setting in cfg.regularization:
            part=prediction_table[(prediction_table.target==target)&(prediction_table.setting==setting)]
            baseline=part[part.model=='behavior'].sort_values('trial_index')
            control=part[part.model=='coverage_control'].sort_values('trial_index')
            reference=part[part.model=='training_mean'].sort_values('trial_index')
            coverage_changes=part[part.model=='coverage_changes'].sort_values('trial_index')
            last_reward=(part[part.model=='last_reward_control'].sort_values('trial_index')
                         if target=='reward_history' else None)
            y=baseline.observed.to_numpy()
            for model,rows in part.groupby('model',sort=False):
                rows=rows.sort_values('trial_index')
                np.testing.assert_array_equal(rows.trial_index,baseline.trial_index)
                loss=losses(target,y,rows.prediction.to_numpy())
                gain=losses(target,y,baseline.prediction.to_numpy())-loss
                control_gain=losses(target,y,control.prediction.to_numpy())-loss
                interval=np.quantile(gain[sampled].mean(axis=1),[.025,.975])
                coverage_interval=np.quantile(control_gain[sampled].mean(axis=1),[.025,.975])
                change_gain=losses(target,y,coverage_changes.prediction.to_numpy())-loss
                change_interval=np.quantile(change_gain[sampled].mean(axis=1),[.025,.975])
                last_gain=(losses(target,y,last_reward.prediction.to_numpy())-loss
                           if last_reward is not None else np.full(len(y),np.nan))
                last_interval=(np.quantile(last_gain[sampled].mean(axis=1),[.025,.975])
                               if last_reward is not None else [np.nan,np.nan])
                summaries.append(dict(target=target,setting=setting,model=model,test_trials=len(rows),
                    **metrics(target,y,rows.prediction.to_numpy(),rows.current_choice.to_numpy()),
                    loss_gain_vs_behavior=float(gain.mean()),gain_ci_low=interval[0],gain_ci_high=interval[1],
                    loss_gain_vs_coverage=float(control_gain.mean()),coverage_gain_ci_low=coverage_interval[0],
                    coverage_gain_ci_high=coverage_interval[1],
                    loss_gain_vs_training_mean=float((losses(target,y,reference.prediction.to_numpy())-loss).mean()),
                    loss_gain_vs_coverage_changes=float(change_gain.mean()),
                    coverage_changes_gain_ci_low=change_interval[0],coverage_changes_gain_ci_high=change_interval[1],
                    loss_gain_vs_last_reward=float(last_gain.mean()),last_reward_gain_ci_low=last_interval[0],
                    last_reward_gain_ci_high=last_interval[1]))
    summary=pd.DataFrame(summaries)
    summary.to_csv(output/'prediction_summary.csv',index=False)
    prediction_table.to_csv(output/'held_out_predictions.csv',index=False)
    pd.DataFrame(fold_records).to_csv(output/'fold_evaluation.csv',index=False)
    pd.DataFrame(cluster_records).to_csv(output/'training_only_cluster_assignments.csv',index=False)
    pd.concat(feature_records,ignore_index=True).to_csv(output/'held_out_cluster_features.csv',index=False)
    pd.DataFrame(coefficient_records).to_csv(output/'standardized_coefficients.csv',index=False)
    pd.DataFrame(audits).to_csv(output/'temporal_audit.csv',index=False)
    frame.to_csv(output/'trial_eligibility.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(output,summary,prediction_table,pd.DataFrame(fold_records),cv_description)
    primary=summary[summary.setting=='primary']
    report=(f'December 10: training-only cluster-frequency decoding.\n'
        f'{len(frame)} source trials; {frame.reward_history_eligible.sum()} eligible history targets; '
        f'{frame.next_choice_eligible.sum()} eligible next-choice targets. '
        +split_methods+'\n\n'
        +primary.to_string(index=False)+'\n\nTraining-only cluster audits:\n'+pd.DataFrame(audits).to_string(index=False)+'\n')
    (output/'results_summary.txt').write_text(report)
    (output/'methods.txt').write_text(
        'Targets: preceding five completed choice trials reward fraction (exclude current reward); '
        'immediately following canonical left/right choice, never skip an invalid next trial. '
        'History uses all audited choice trials, not only neural plot rows; unknown outcomes invalidate '
        'history. No-response trials are excluded from the completed-choice history. '
        'Current trial neural features: existing single-trial peak states, 100 ms spike bins and 100 ms '
        'Gaussian temporal smoothing, search ±0.5 s. Multiple bouts averaged within trial. No centered '
        'or trailing across-trial response averaging. All Gaussian support included: latest current '
        'bout offset +0.9 s must precede next cue; current outcome must also precede next cue. '
        +split_methods+

        'Test-target eligibility is fixed independently of predictive performance. '
        'Discover neuron support (>=50% defined consecutive transitions for BOTH events) and three '
        'complete-linkage clusters afresh within each outer training set, from aligned onset/offset '
        'directed transition mismatch distances. No existing full-recording cluster labels or support '
        'filters are used. Starting population is the existing 318 CP/ACB recording cohort, whose '
        'initial recording/QC selection was not rediscovered inside folds. Cluster IDs are fold-specific '
        'and ordered by training mean onset phase; do not interpret them as the earlier C1/C2/C3. '
        'Features: each group’s before/near/after/undefined fractions for both events (24 inputs). '
        'Coverage-only control uses six undefined fractions; secondary change model adds immediately '
        'preceding canonical-trial differences (24 more), missing when no valid adjacent neural trial. '
        'No past/future reward labels enter the neural-only model. Reward-history context baseline '
        'uses current choice/outcome/interaction, current scheduled reward probabilities, recording '
        'minute, mean bout duration and bout count; critically it omits the prior outcomes that '
        'define the target. Next-choice behavior baseline adds four preceding canonical choices and '
        'outcomes. Compare train-mean, behavior/context, neural-only, behavior+coverage, '
        'behavior+all cluster fractions, and behavior+fractions+changes. Additional interpretation checks: '
        'neural-only fractions+changes; behavior+coverage+coverage changes; for reward history, '
        'context plus immediately previous choice/reward, versus that control plus fractions+changes. '
        'The last-reward control knows one of the five constituent outcomes, not the complete target. '
        'These added controls were prompted by the initial positive history-change result, so they '
        'are exploratory interpretation checks, not a newly predeclared confirmatory analysis. '
        'Fit imputation/scaling/model only on training rows. Ridge regression for history, '
        'L2 logistic regression for next choice; derive switching probabilities from next-choice '
        'probability and current choice. Clip history predictions to [0,1]. Primary fixed alpha=100 '
        'and C=0.1; stronger/weaker regularization are declared sensitivity checks, never selected '
        'using held-out outcomes. Primary metrics MSE and log loss; report R2/correlation and AUC/accuracy '
        'as secondary metrics. Positive paired loss gain means neural model improves on reference. '
        'Approximate paired 95% intervals: 2000 moving-block resamples, length 20, separately within '
        'each outer test fold, holding trained models fixed. Intervals do not include model-retraining '
        'uncertainty or adjust for all exploratory models. Perturbing all nontraining states leaves '
        'cluster discovery unchanged; perturbing future states leaves preceding neural inputs '
        'unchanged. Current-task decoding of history and prospective choice prediction are distinct; '
        'neither establishes causality or subjective reward expectation. One recording only.\n')
    print(primary.round(4).to_string(index=False),flush=True)
    print(output,flush=True)
