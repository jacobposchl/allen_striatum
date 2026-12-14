"""Direct stay/switch regression, without assuming an RL learning mechanism."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from src.data.recording import Recording

BASE=['reward','right_choice','recent_reward','prior_same_side_fraction','previous_stay',
      'time','time2','time3','pre_population','post_population','pre_contrast','post_licks']


def prepare(cfg):
    t=pd.read_csv(Path(cfg.source)/'trial_features.csv').sort_values('stored_trial_index').reset_index(drop=True)
    t['reward']=t.rewarded
    t['right_choice']=t.animal_response
    t['recent_reward']=t.reward.shift(1).rolling(cfg.history_trials,min_periods=1).mean().fillna(.5)
    previous_right=t.right_choice.shift(1).rolling(cfg.history_trials,min_periods=1).mean().fillna(.5)
    t['prior_same_side_fraction']=np.where(t.right_choice.eq(1),previous_right,1-previous_right)
    t['previous_stay']=t.right_choice.eq(t.right_choice.shift(1)).astype(float)
    t.loc[0,'previous_stay']=.5
    t['next_stay']=t.right_choice.eq(t.right_choice.shift(-1)).astype(int)
    t['next_stored_trial_index']=t.stored_trial_index.shift(-1)
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        licks=np.sort(np.concatenate([rec.events(side+'_lick')-origin for side in ['left','right']]))
    t['post_licks']=np.searchsorted(licks,t.outcome_time+t.post_window_duration_s)-np.searchsorted(licks,t.outcome_time)
    # Require adjacent recorded trials so an omitted/invalid intervening trial cannot obscure the transition.
    t=t.loc[t.next_stored_trial_index.eq(t.stored_trial_index+1)].copy().reset_index(drop=True)
    assert np.isfinite(t[BASE+['post_contrast']]).all().all()
    return t


def matrix(t):
    names=BASE+['post_contrast','reward_x_post_contrast']
    x=t[BASE+['post_contrast']].to_numpy(float)
    center=x.mean(0);scale=x.std(0);scale[scale<1e-9]=1
    # Leave outcome binary; the contrast coefficient is then the omission slope.
    j=names.index('reward');center[j]=0;scale[j]=1
    x=(x-center)/scale
    x=np.column_stack([x,t.reward.to_numpy()*x[:,-1]])
    return x,names,center,scale


def fit(x,y,c):
    return LogisticRegression(C=c,max_iter=3000,solver='lbfgs').fit(x,y)


def run(cfg):
    output=Path(cfg.output);output.mkdir(parents=True,exist_ok=True)
    t=prepare(cfg);x,names,center,scale=matrix(t);y=t.next_stay.to_numpy()
    fitted=fit(x,y,cfg.regularization_c)
    base=fit(x[:,:len(BASE)],y,cfg.regularization_c)
    contrast_index=names.index('post_contrast');interaction_index=names.index('reward_x_post_contrast')
    grid=np.linspace(-1.5,1.5,61)
    def effects(model):
        w=model.coef_[0]
        slopes=[w[contrast_index],w[contrast_index]+w[interaction_index]]
        curves=[]
        for reward in [0,1]:
            subset=x[t.reward.eq(reward)].copy()
            values=[]
            for value in grid:
                subset[:,contrast_index]=value;subset[:,interaction_index]=reward*value
                values.append(model.predict_proba(subset)[:,1].mean())
            curves.append(values)
        return np.asarray(slopes),np.asarray(curves)
    slopes,curves=effects(fitted)
    rng=np.random.default_rng(cfg.seed);boot_slopes=[];boot_curves=[];boot_interaction=[]
    n=len(t);block=int(cfg.bootstrap_block_trials)
    for repeat in range(cfg.bootstrap_repeats):
        starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
        ids=np.concatenate([np.arange(s,s+block) for s in starts])[:n]
        if len(np.unique(y[ids]))<2: continue
        model=fit(x[ids],y[ids],cfg.regularization_c)
        bs,bc=effects(model);boot_slopes.append(bs);boot_curves.append(bc)
        boot_interaction.append(model.coef_[0,interaction_index])
    boot_slopes=np.asarray(boot_slopes);boot_curves=np.asarray(boot_curves)
    rows=[];raw=[];curve_rows=[]
    for reward,label in [(0,'Omission'),(1,'Reward')]:
        subset=t.loc[t.reward.eq(reward)]
        interval=np.quantile(boot_slopes[:,reward],[.025,.975])
        lo,hi=np.quantile(boot_curves[:,reward],[.025,.975],axis=0)
        rows.append(dict(outcome=label,trials=len(subset),stays=int(subset.next_stay.sum()),
                         stay_fraction=subset.next_stay.mean(),contrast_log_odds_per_sd=slopes[reward],
                         odds_ratio=np.exp(slopes[reward]),odds_ratio_low=np.exp(interval[0]),odds_ratio_high=np.exp(interval[1])))
        for value,prob,low,high in zip(grid,curves[reward],lo,hi):
            curve_rows.append(dict(outcome=label,contrast_sd=value,p_stay=prob,low=low,high=high))
        bins=pd.qcut(subset.post_contrast,3,labels=False,duplicates='drop')
        for b,part in subset.groupby(bins):
            raw.append(dict(outcome=label,tertile=int(b),trials=len(part),stays=int(part.next_stay.sum()),
                            p_stay=part.next_stay.mean(),mean_contrast_hz=part.post_contrast.mean()))
    summary=pd.DataFrame(rows);raw=pd.DataFrame(raw)
    t['predicted_stay']=fitted.predict_proba(x)[:,1]
    t['baseline_predicted_stay']=base.predict_proba(x[:,:len(BASE)])[:,1]
    t['post_contrast_sd']=x[:,contrast_index]
    t.to_csv(output/'trial_transitions.csv',index=False)
    summary.to_csv(output/'outcome_effects.csv',index=False)
    raw.to_csv(output/'observed_stay_by_activity.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(output/'adjusted_stay_curves.csv',index=False)
    pd.DataFrame(dict(parameter=names,coefficient=fitted.coef_[0])).to_csv(output/'coefficients.csv',index=False)
    interaction=fitted.coef_[0,interaction_index]
    interval=np.quantile(boot_interaction,[.025,.975])
    pd.DataFrame([dict(coefficient=interaction,low=interval[0],high=interval[1],bootstrap_samples=len(boot_interaction))]).to_csv(output/'outcome_interaction.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    fig,axes=plt.subplots(2,2,figsize=(11,8),sharey=True)
    colors=['#cc79a7','#009e73']
    for reward,label in [(0,'Omission'),(1,'Reward')]:
        part=raw.loc[raw.outcome.eq(label)]
        axes[0,reward].plot(part.tertile,part.p_stay,'o-',color=colors[reward])
        for row in part.itertuples():
            axes[0,reward].annotate(f'{row.stays}/{row.trials}',(row.tertile,row.p_stay),xytext=(0,9),textcoords='offset points',ha='center')
        axes[0,reward].set(title=f'After {label.lower()}: observed',xticks=[0,1,2],xticklabels=['Low','Middle','High'],
                           xlabel='Delayed − near-lick group activity',ylabel='Probability of staying',ylim=(0,1.08))
        lo,hi=np.quantile(boot_curves[:,reward],[.025,.975],axis=0)
        axes[1,reward].plot(grid,curves[reward],color=colors[reward])
        axes[1,reward].fill_between(grid,lo,hi,color=colors[reward],alpha=.2)
        axes[1,reward].set(title='Adjusted for history, time, population rate and licking',
                           xlabel='Post-outcome delayed − near-lick activity (SD)',ylabel='Predicted probability of staying')
    fig.suptitle('Does outcome-period group activity predict the next choice?',fontsize=15)
    fig.tight_layout(rect=(0,.09,1,.95))
    fig.text(.08,.025,'Only adjacent valid trials. Activity measured 0–1 s after outcome; next choice is never used as a predictor.\n'
             'Adjusted curves: regularized logistic model; bands = 95% moving-block bootstrap intervals (20 transitions/block).\n'
             'Fixed groups discovered on this session. Exploratory associations; no causal or independent-validation claim.',fontsize=9)
    fig.savefig(output/'outcome_next_choice.png',dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))
    print(raw.to_string(index=False))
    print(f'Reward-minus-omission slope interaction: {interaction:.3f}, bootstrap interval {interval}')
