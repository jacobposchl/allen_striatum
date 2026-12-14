"""Exploratory behavioral relevance of fixed lick-timing groups."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.experiments.tuning.lick_group_behavior_model import design,evaluate,fit

MODELS=['RL','RL_time','RL_time_population','RL_time_groups','RL_time_groups_choice','RL_time_groups_update']


def prepare(cfg):
    source,timing=Path(cfg.source),Path(cfg.timing_source)
    trials=pd.read_csv(source/'trials.csv').sort_values('goCue_start_time').reset_index(drop=True)
    membership=pd.read_csv(timing/'cluster_membership.csv')
    shown=pd.read_csv(timing/'learned_embedding_umap/neuron_umap_coordinates.csv')
    selected=shown.loc[shown.condition.eq(cfg.group_condition),'unit_id']
    groups=membership.loc[membership.condition.eq(cfg.group_condition)&membership.unit_id.isin(selected)].copy()
    assert set(groups.cluster)=={1,2}
    units=pd.read_csv(timing/'units.csv').iloc[groups.unit_index].reset_index(drop=True)
    np.testing.assert_array_equal(units.id,groups.unit_id)
    cue=trials.goCue_start_time.to_numpy()
    outcome=trials.outcome_time.to_numpy()
    assert trials.usable.all() and np.all(np.diff(cue)>0) and np.isfinite(outcome).all()
    assert (outcome>=cue).all()
    post_end=outcome+cfg.post_outcome_s
    # Never allow an update predictor to contain activity from the next decision.
    post_end[:-1]=np.minimum(post_end[:-1],cue[1:])
    assert (post_end>outcome).all()
    post_duration=post_end-outcome
    with Recording(cfg.recording) as recording:
        origin=float(recording.info['origin_s'])
        pre=[];post=[]
        for row in units.itertuples():
            spikes=recording.spikes(int(row.source_unit_row))-origin
            pre.append((np.searchsorted(spikes,cue)-np.searchsorted(spikes,cue-cfg.pre_cue_s))/cfg.pre_cue_s)
            post.append((np.searchsorted(spikes,post_end)-np.searchsorted(spikes,outcome))/post_duration)
    pre,post=np.asarray(pre).T,np.asarray(post).T
    table=trials[['stored_trial_index','goCue_start_time','outcome_time','animal_response','rewarded',
                  'reward_probabilityL','reward_probabilityR']].copy()
    table['post_window_duration_s']=post_duration
    table['time']=cue/60/75
    table['time2']=table.time**2;table['time3']=table.time**3
    for name,rates in [('pre',pre),('post',post)]:
        table[name+'_population']=rates.mean(axis=1)
        for group in [1,2]: table[f'{name}_group{group}']=rates[:,groups.cluster.eq(group)].mean(axis=1)
        table[name+'_contrast']=table[name+'_group2']-table[name+'_group1']
    print(f'{len(table)} trials; fixed groups: {groups.groupby("cluster").size().to_dict()}; truncated post windows: {sum(post_duration<cfg.post_outcome_s)}',flush=True)
    return table,groups


def score(y,p):
    return dict(log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
                accuracy=float(np.mean((p>=.5)==y)),brier=float(np.mean((p-y)**2)))


def run(cfg):
    output=Path(cfg.output); output.mkdir(parents=True,exist_ok=True)
    table,groups=prepare(cfg)
    table.to_csv(output/'trial_features.csv',index=False)
    groups.to_csv(output/'fixed_groups.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    y=table.animal_response.to_numpy(np.int64);r=table.rewarded.to_numpy(np.int64)
    n=len(y);rng=np.random.default_rng(cfg.seed)
    metrics=[];predictions=[];parameters=[];diagnostics=[]
    for model in MODELS:
        folds=[('full',n,n)]+[(f'forward_{i+1}',int(n*f),min(n,int(n*(f+cfg.test_fraction)+1e-9)))
                             for i,f in enumerate(cfg.training_fractions)]
        for fold,train_end,test_end in folds:
            pre,post,pre_names,post_names=design(table,model,train_end)
            result=fit(y[:train_end],r[:train_end],pre[:train_end],post[:train_end],cfg,rng)
            probability,error,alpha,q=evaluate(result.x,y,r,pre,post)
            start=0 if fold=='full' else train_end
            stop=n if fold=='full' else test_end
            metrics.append(dict(model=model,fold=fold,training_trials=train_end,test_trials=stop-start,
                                **score(y[start:stop],probability[start:stop])))
            diagnostics.append(dict(model=model,fold=fold,converged=bool(result.success),message=str(result.message),
                                    objective=result.fun,iterations=result.nit))
            pred=table.iloc[start:stop][['stored_trial_index','goCue_start_time','animal_response','rewarded']].copy()
            pred['model'],pred['fold']=model,fold
            pred['p_right']=probability[start:stop];pred['rpe']=error[start:stop]
            pred['learning_rate']=alpha[start:stop]
            pred['q_left'],pred['q_right']=q[start:stop].T
            predictions.append(pred)
            names=['reward_learning_logit','omission_learning_logit','forgetting_logit','log_beta','right_bias','perseveration']
            names+=['choice_'+name for name in pre_names]+['update_'+name for name in post_names]
            parameters.extend(dict(model=model,fold=fold,parameter=name,value=value) for name,value in zip(names,result.x))
            # A future outcome or update covariate cannot affect the current choice probability.
            if fold=='full':
                k=n//2
                changed=post.copy();changed[k:]+=3
                rp=r.copy();rp[k:]=1-rp[k:]
                check=evaluate(result.x,y,rp,pre,changed)[0]
                np.testing.assert_allclose(check[:k+1],probability[:k+1],atol=1e-12)
        print(model,metrics[-5]['log_loss'],'full loss;',np.mean([m['log_loss'] for m in metrics[-4:]]),'forward mean',flush=True)
    predictions=pd.concat(predictions,ignore_index=True)
    parameters=pd.DataFrame(parameters)
    pd.DataFrame(metrics).to_csv(output/'fold_scores.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(output/'fit_diagnostics.csv',index=False)
    parameters.to_csv(output/'parameters.csv',index=False)
    predictions.to_csv(output/'predictions.csv',index=False)
    rows=[]
    for model in MODELS:
        for label,mask in [('full',predictions.fold.eq('full')),('forward',predictions.fold.str.startswith('forward'))]:
            part=predictions.loc[mask&predictions.model.eq(model)]
            rows.append(dict(model=model,evaluation=label,trials=len(part),**score(part.animal_response.to_numpy(),part.p_right.to_numpy())))
    summary=pd.DataFrame(rows)
    summary.to_csv(output/'model_scores.csv',index=False)
    # Local predictive differences retain short-lived effects rather than averaging them away.
    local=predictions.copy()
    local['period_start_min']=(local.goCue_start_time/60//15)*15
    local_rows=[]
    for (model,fold,period),part in local.groupby(['model','fold','period_start_min']):
        local_rows.append(dict(model=model,fold=fold,period_start_min=period,trials=len(part),
                               **score(part.animal_response.to_numpy(),part.p_right.to_numpy())))
    pd.DataFrame(local_rows).to_csv(output/'period_scores.csv',index=False)
    fig,axes=plt.subplots(3,1,figsize=(13,11),gridspec_kw={'height_ratios':[1,1.2,1]})
    x=np.arange(len(MODELS)); names=['RL','+ time','+ population','+ groups','groups: choice','groups: update']
    for offset,label,color in [(-.18,'full','#4c78a8'),(.18,'forward','#f58518')]:
        values=summary.loc[summary.evaluation.eq(label)].set_index('model').loc[MODELS,'log_loss']
        axes[0].bar(x+offset,values,width=.36,label=label,color=color)
    axes[0].set(xticks=x,xticklabels=names,ylabel='Choice log loss (lower is better)')
    axes[0].legend(frameon=False)
    for model,label in [('RL_time','Behavior + time'),('RL_time_population','+ population activity'),('RL_time_groups','+ timing groups')]:
        part=predictions.loc[predictions.model.eq(model)&predictions.fold.eq('full')]
        axes[1].plot(part.goCue_start_time/60,part.p_right,lw=1.2,label=label)
    axes[1].scatter(table.goCue_start_time/60,y,s=5,c='black',alpha=.3,label='Actual choice')
    axes[1].set(ylabel='Probability of right choice',xlabel='Recording time (min)')
    axes[1].legend(frameon=False,ncol=2,fontsize=9)
    part=predictions.loc[predictions.model.eq('RL_time_groups')&predictions.fold.eq('full')]
    for reward,color,label in [(1,'#009e73','Reward'),(0,'#cc79a7','Omission')]:
        subset=part.loc[part.rewarded.eq(reward)]
        axes[2].scatter(subset.goCue_start_time/60,subset.learning_rate,s=10,c=color,label=label)
    axes[2].set(xlabel='Recording time (min)',ylabel='Fitted learning rate',ylim=(0,1))
    axes[2].legend(frameon=False)
    fig.suptitle('Do fixed lick-timing groups help explain choice and learning?',fontsize=16)
    fig.tight_layout(rect=(0,.07,1,.96))
    fig.text(.08,.02,'Groups fixed from left-omission timing clusters; all usable trials included. Pre-cue rates predict choice; post-outcome rates modulate later updates.\n'
             'Forward scores: expanding training prefixes, final 40% of trials. Groups were discovered on the full session: exploratory, not independent validation.\n'
             'Neural/time coefficients regularized. Model RPE and learning rate are inferred quantities, not measured dopamine.',fontsize=9)
    fig.savefig(output/'behavior_model_comparison.png',dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False),flush=True)
