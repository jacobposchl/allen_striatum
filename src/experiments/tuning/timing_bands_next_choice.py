"""Prospective next-choice association of causal population bout-offset timing features."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def trailing_peaks(rates, offsets, width):
    """Use only current and previous bout-containing trials; require full windows."""
    result=np.full(rates.shape[:3],np.nan)
    for index in range(width-1,len(rates)):
        result[index],_=peak_timing(rates[index-width+1:index+1].mean(0,dtype=np.float64),offsets)
    return result


def prepare(cfg):
    root=Path(cfg.timing_source);source_cfg=OmegaConf.load(root/'config.yaml')
    trials=pd.read_csv(root/'trials.csv');bouts=pd.read_csv(root/'included_bouts.csv')
    membership=pd.read_csv(Path(cfg.group_source)/'group_membership.csv')
    reference_ids=membership.loc[membership.eligible_both_outcomes & membership.group.eq('lower'),'id']
    with np.load(root/'cache/peak_timing.npz') as cache:
        rates,offsets,unit_ids,events=cache['trial_rate_hz'],cache['offsets_s'],cache['unit_ids'],cache['event_types']
    index=pd.Index(unit_ids).get_indexer(reference_ids)
    if (index<0).any():raise ValueError('Reference unit missing from firing cache')
    event=int(np.flatnonzero(events=='offset')[0])
    peaks=trailing_peaks(rates,offsets,int(cfg.trailing_trials))
    values=peaks[:,index,event]
    valid=np.isfinite(values);count=valid.sum(1)
    mean=np.divide(np.nansum(values,axis=1),count,out=np.full(len(values),np.nan),where=count>0)
    change=np.r_[np.nan,np.diff(mean)]
    with Recording(source_cfg.recording) as recording:audited,_=audit_trials(recording)
    if not np.array_equal(audited.index.to_numpy(),np.arange(len(audited))):
        raise ValueError('Expected canonical chronological trial rows')
    choice=audited.animal_response.where(audited.usable & audited.animal_response.isin([0,1]))
    reward=audited.rewarded.where(audited.usable & audited.animal_response.isin([0,1]))
    behavior=pd.DataFrame(index=audited.index)
    base_columns=[]
    for lag in range(5):
        for name,series in [('choice',choice),('reward',reward)]:
            field=f'{name}_lag{lag}';behavior[field]=series.shift(lag);base_columns.append(field)
    behavior['choice_x_reward']=choice*reward
    behavior['probability_left']=audited.reward_probabilityL
    behavior['probability_right']=audited.reward_probabilityR
    behavior['recording_minute']=audited.goCue_start_time/60
    base_columns+=['choice_x_reward','probability_left','probability_right','recording_minute']
    frame=trials.merge(behavior,left_on='trial_index',right_index=True,validate='one_to_one',sort=False)
    current=audited.loc[frame.trial_index]
    following=audited.reindex(frame.trial_index.to_numpy()+1)
    frame['next_trial_index']=frame.trial_index+1
    frame['next_stored_trial_index']=following.stored_trial_index.to_numpy()
    frame['next_cue_s']=following.goCue_start_time.to_numpy()
    frame['next_right']=following.animal_response.to_numpy()
    frame['current_right']=current.animal_response.to_numpy()
    frame['current_reward']=current.rewarded.to_numpy()
    frame['current_usable']=current.usable.to_numpy()
    frame['next_usable']=following.usable.eq(True).to_numpy()
    frame['adjacent_stored_ids']=following.stored_trial_index.to_numpy()==current.stored_trial_index.to_numpy()+1
    duration=bouts.groupby('trial_index').duration_s.mean()
    frame['bout_duration_s']=frame.trial_index.map(duration)
    frame['bout_count']=frame.bouts
    frame['missing_peak_fraction']=1-count/len(reference_ids)
    frame['offset_peak_ms']=mean*1000
    frame['offset_change_ms']=change*1000
    frame['reward_x_peak']=frame.current_reward*frame.offset_peak_ms
    frame['reward_x_change']=frame.current_reward*frame.offset_change_ms
    base_columns+=['bout_duration_s','bout_count','missing_peak_fraction']
    # Account for all bins used by the source Gaussian filter, not just the peak-search interval.
    lookahead=float(source_cfg.response_stop_s)+np.ceil(4*float(source_cfg.smooth_sigma_s)/float(source_cfg.bin_size_s))*float(source_cfg.bin_size_s)
    end=frame.trial_index.map(bouts.groupby('trial_index').offset_s.max()).to_numpy()+lookahead
    first=[];available=[]
    for i,row in enumerate(frame.itertuples()):
        start=max(0,i-int(cfg.trailing_trials)) # delta includes the preceding trailing window
        first.append(min(int(frame.trial_index.iloc[start]),max(0,int(row.trial_index)-4)))
        available.append(end[start:i+1].max())
    frame['feature_first_trial']=first
    frame['feature_available_s']=available
    frame['available_before_next_cue']=frame.feature_available_s<frame.next_cue_s
    frame['finite_neural']=frame[['offset_peak_ms','offset_change_ms']].notna().all(axis=1)
    keep=(frame.current_usable & frame.next_usable & frame.adjacent_stored_ids &
          frame.next_right.isin([0,1]) & frame.available_before_next_cue & frame.finite_neural)
    excluded=frame.loc[~keep].copy();frame=frame.loc[keep].reset_index(drop=True)
    frame['next_right']=frame.next_right.astype(int)
    frame['next_switch']=frame.next_right.ne(frame.current_right).astype(int)
    if not frame.trial_index.is_monotonic_increasing:raise ValueError('Unordered transitions')
    return frame,excluded,base_columns,reference_ids.to_numpy()


def metrics(y,probability,current):
    switch=(y!=current).astype(int);p_switch=np.where(current==1,1-probability,probability)
    return dict(log_loss=log_loss(y,probability,labels=[0,1]),brier=brier_score_loss(y,probability),
                next_choice_auc=roc_auc_score(y,probability),accuracy=np.mean((probability>=.5)==y),
                switch_auc=roc_auc_score(switch,p_switch))


def block_interval(values,block,repeats,rng):
    draws=[];n=len(values)
    for _ in range(repeats):
        starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
        indices=np.concatenate([np.arange(s,s+block) for s in starts])[:n]
        draws.append(values[indices].mean())
    return np.quantile(draws,[.025,.975])


def run(cfg):
    output=Path(cfg.output);frame,excluded,base_columns,reference=prepare(cfg)
    neural=['offset_peak_ms','offset_change_ms']
    designs={'behavior_only':base_columns,'neural_only':neural,
             'behavior_plus_offset':base_columns+neural,
             'behavior_plus_offset_interaction':base_columns+neural+['reward_x_peak','reward_x_change']}
    blocks=np.array_split(np.arange(int(cfg.initial_training_trials),len(frame)),int(cfg.test_blocks))
    predictions={};fold_rows=[];fold_assignment=np.full(len(frame),-1,int)
    coefficients=[]
    for regularization in cfg.regularization_c:
        for model,fields in designs.items():
            predicted=np.full(len(frame),np.nan)
            for fold,test in enumerate(blocks):
                first=int(frame.loc[test,'feature_first_trial'].min())
                train=(frame.next_trial_index<first).to_numpy()
                if train.sum()<100 or frame.loc[train,'next_right'].nunique()!=2:
                    raise ValueError('Insufficient past training data/classes')
                if frame.loc[train,'next_trial_index'].max()>=first:raise AssertionError('Temporal overlap')
                fitted=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                    LogisticRegression(C=float(regularization),max_iter=3000,solver='lbfgs'))
                fitted.fit(frame.loc[train,fields],frame.loc[train,'next_right'])
                predicted[test]=fitted.predict_proba(frame.loc[test,fields])[:,1]
                fold_assignment[test]=fold+1
                fold_rows.append(dict(C=regularization,model=model,fold=fold+1,training_trials=int(train.sum()),
                    test_trials=len(test),first_training_trial=int(frame.loc[train,'trial_index'].min()),
                    last_training_target_trial=int(frame.loc[train,'next_trial_index'].max()),
                    first_test_feature_trial=first,first_test_trial=int(frame.loc[test,'trial_index'].min()),
                    last_test_trial=int(frame.loc[test,'trial_index'].max()),
                    log_loss=log_loss(frame.loc[test,'next_right'],predicted[test],labels=[0,1])))
                if float(regularization)==float(cfg.primary_c):
                    coefficients.extend(dict(model=model,fold=fold+1,feature=field,coefficient=coef)
                        for field,coef in zip(fields,fitted[-1].coef_[0]))
            predictions[float(regularization),model]=predicted
        print(f'Completed chronological next-choice models at C={regularization}',flush=True)
    scored=fold_assignment>0;y=frame.next_right.to_numpy()[scored];current=frame.current_right.to_numpy()[scored]
    summary=[];rng=np.random.default_rng(cfg.seed)
    for (regularization,model),predicted in predictions.items():
        probability=np.clip(predicted[scored],1e-9,1-1e-9)
        baseline=np.clip(predictions[regularization,'behavior_only'][scored],1e-9,1-1e-9)
        loss=-(y*np.log(probability)+(1-y)*np.log(1-probability))
        baseline_loss=-(y*np.log(baseline)+(1-y)*np.log(1-baseline))
        gain=baseline_loss-loss
        interval=block_interval(gain,int(cfg.bootstrap_block_trials),int(cfg.bootstrap_repeats),rng)
        summary.append(dict(C=regularization,model=model,test_trials=int(scored.sum()),
            switches=int(frame.loc[scored,'next_switch'].sum()),**metrics(y,probability,current),
            log_loss_gain_vs_behavior=gain.mean(),gain_ci_low=interval[0],gain_ci_high=interval[1]))
        if regularization==float(cfg.primary_c):
            frame[f'{model}_p_next_right']=predicted
            frame[f'{model}_p_switch']=np.where(frame.current_right.eq(1),1-predicted,predicted)
    frame['test_fold']=fold_assignment
    output.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output/'trial_predictions.csv',index=False);excluded.to_csv(output/'excluded_transitions.csv',index=False)
    summary=pd.DataFrame(summary);summary.to_csv(output/'prediction_summary.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(output/'fold_evaluation.csv',index=False)
    pd.DataFrame(coefficients).to_csv(output/'standardized_coefficients.csv',index=False)
    pd.DataFrame({'unit_id':reference}).to_csv(output/'reference_units.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    observed=[]
    for reward,part in frame.loc[scored].groupby('current_reward'):
        bins=pd.qcut(part.offset_peak_ms,3,labels=False,duplicates='drop')
        for group,rows in part.groupby(bins):
            observed.append(dict(outcome='Rewarded' if reward else 'Omission',tertile=int(group),
                mean_peak_ms=rows.offset_peak_ms.mean(),trials=len(rows),switches=int(rows.next_switch.sum()),
                observed_switch_fraction=rows.next_switch.mean(),
                behavior_predicted_switch=rows.behavior_only_p_switch.mean(),
                neural_predicted_switch=rows.behavior_plus_offset_p_switch.mean()))
    observed=pd.DataFrame(observed);observed.to_csv(output/'switching_by_timing.csv',index=False)
    plot(output,summary,observed,cfg)
    (output/'methods.txt').write_text(
        'Question: does the shared bout-offset timing signal add information about the immediately next '
        'left/right choice beyond recent behavior? This is an exploratory prediction test, not a causal test.\n'
        f'Reference: {len(reference)} previously identified lower-half neurons with adequate peak coverage '
        'in both outcomes. Membership was fixed before this next-choice analysis but selected using the '
        'same recording; therefore this is not an independent pre-registered population discovery.\n'
        f'Recompute peak latency from firing curves averaged over current and previous '
        f'{int(cfg.trailing_trials)-1} bout-containing trials, across choices/outcomes. Never use centered '
        'windows. Neural predictors: average finite reference-neuron peak latency and its change since '
        'the previous included trial. Change includes the preceding trailing window. No imputation of '
        'undefined neural features; omit incomplete initial windows. Source is 100-ms bins, 100-ms '
        'Gaussian sigma, peak search +/-0.5 s; all Gaussian-support bins are accounted for.\n'
        'Check the latest included bout offset plus 0.9 s across all response windows precedes the next '
        'canonical trial cue. Target is the immediately following canonical trial, requiring consecutive '
        'stored IDs, usable records and an observed left/right choice. Do not skip over invalid trials '
        'to find a later decision. Use current/past probability values only.\n'
        'Behavior baseline: current and four prior canonical choices and outcomes, current choice*reward, '
        'current left/right scheduled reward probabilities, recording minute, current mean bout duration, '
        'bout count, and missing-peak fraction. Missing past behavior is median-imputed from training '
        'data only. Compare neural-only, baseline plus peak/change, and an outcome-interaction extension.\n'
        f'First {cfg.initial_training_trials} eligible transitions are initial training only; evaluate '
        f'{cfg.test_blocks} subsequent chronological blocks. Each fit uses only earlier trial transitions. '
        'Purge training targets overlapping the earliest raw trial used by any test feature/history. '
        'Imputation, standardization and logistic coefficients are fit on past training rows only. '
        f'Primary fixed ridge-logistic C={cfg.primary_c}; other predeclared C values are sensitivity checks, '
        'not selected by held-out performance. Report held-out log loss (lower better), Brier score, '
        'next-choice AUC and switch AUC. Switching probability is derived consistently from next-right '
        'probability and current choice.\n'
        f'Paired log-loss gain intervals use {cfg.bootstrap_repeats} moving-block bootstrap samples '
        f'with {cfg.bootstrap_block_trials}-transition blocks from the chronological test loss-difference '
        'series. These are approximate descriptive intervals under temporal stability assumptions, '
        'not a causal effect or comprehensive correction for exploratory analyses. Raw switch plots '
        'use test trials split into timing tertiles separately after reward/omission; they are not '
        'adjusted causal effects.\n')
    print(summary.round(4).to_string(index=False))
    print('\nSWITCHING\n'+observed.round(3).to_string(index=False))
    print(f'Eligible transitions: {len(frame)}; test: {scored.sum()}; excluded: {len(excluded)}')


def plot(output,summary,observed,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(1,3,figsize=(16,5.8))
    colors={'Rewarded':'#009e73','Omission':'#e69f00'}
    for ax,outcome in zip(axes[:2],['Rewarded','Omission']):
        part=observed[observed.outcome.eq(outcome)]
        ax.plot(part.mean_peak_ms,part.observed_switch_fraction,'o-',color=colors[outcome],label='Observed switches')
        ax.plot(part.mean_peak_ms,part.behavior_predicted_switch,'s--',color='#555',label='Behavior-only prediction')
        ax.plot(part.mean_peak_ms,part.neural_predicted_switch,'^:',color='#0072b2',label='Behavior + timing prediction')
        for r in part.itertuples():ax.annotate(f'{r.switches}/{r.trials}',(r.mean_peak_ms,r.observed_switch_fraction),
                                              xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set(title=f'After {outcome.lower()}',xlabel='Trailing-window offset peak (ms)',ylabel='Probability of switching next trial',ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,fontsize=8)
    primary=summary[summary.C.eq(float(cfg.primary_c))].set_index('model')
    names=['behavior_only','behavior_plus_offset','behavior_plus_offset_interaction'];part=primary.loc[names]
    axes[2].bar(np.arange(3),part.log_loss,color=['#999','#0072b2','#56b4e9'])
    axes[2].set(xticks=np.arange(3),xticklabels=['Behavior','Behavior\n+ timing','Behavior + timing\n+ outcome interaction'],
                ylabel='Held-out log loss (lower is better)',title='Does timing add predictive information?')
    for i,value in enumerate(part.log_loss):axes[2].text(i,value+.01,f'{value:.3f}',ha='center',fontsize=10)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Do timing bands predict the next decision?',fontsize=17)
    fig.text(.5,.025,'Past/current neural data only · Chronological training/testing · Tertile plots show held-out trials',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(output/'timing_bands_next_choice.png',dpi=int(cfg.dpi));plt.close(fig)
