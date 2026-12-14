"""Matched descriptive comparison of previously learned embedding directions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.common.analysis import sha256
from src.experiments.tuning.lick_timing_clusters import CONDITIONS
from src.experiments.tuning.lick_bout_response_directions import group_means
from src.experiments.tuning.reduced_rank_response import trial_splits


def fit_mapping(scores, target, condition):
    """Fit the same unpenalized temporal readout for every fixed low-rank basis."""
    if any(not np.any(condition == c) for c in range(4)):
        raise ValueError('Readout training requires all four conditions')
    score_mean = np.stack([scores[condition == c].mean(0) for c in range(4)])
    target_mean = np.stack([target[condition == c].mean(0) for c in range(4)])
    coefficient, _, rank, _ = np.linalg.lstsq(
        scores-score_mean[condition], target-target_mean[condition], rcond=None)
    if rank != scores.shape[1]:
        raise ValueError('Direction scores are rank deficient in this training split')
    return coefficient, score_mean, target_mean


def predict_mapping(model, scores, condition):
    coefficient, score_mean, target_mean = model
    return (scores-score_mean[condition]) @ coefficient + target_mean[condition]


def evaluate(target, prediction, baseline, points, condition):
    rows = []
    for c,name in [(-1,'pooled')]+list(enumerate(CONDITIONS)):
        mask = np.ones(len(target),bool) if c<0 else condition==c
        rows.append(dict(metric='single_trial_response',condition=name,observations=int(mask.sum()),
                         residual_r2=1-np.sum((target[mask]-prediction[mask])**2)
                         /np.sum((target[mask]-baseline[mask])**2)))
    grouping = points.unit_index.to_numpy()*4+condition
    observed, inverse = group_means(target,grouping)
    estimated, _ = group_means(prediction,grouping)
    mean_baseline, _ = group_means(baseline,grouping)
    rows.append(dict(metric='mean_response_profile',condition='pooled',observations=len(observed),
                     residual_r2=1-np.sum((observed-estimated)**2)/np.sum((observed-mean_baseline)**2)))
    residual = target-observed[inverse]
    predicted_change = prediction-estimated[inverse]
    rows.append(dict(metric='within_neuron_condition_trial_change',condition='pooled',observations=len(target),
                     residual_r2=1-np.sum((residual-predicted_change)**2)/np.sum(residual**2)))
    return rows


def plot_comparison(output, table, n_trials, n_points):
    names = ['old_1','new_1','new_2','new_3']
    labels = ['Old axis\n1 direction','New axis\n1 direction','New axes\n2 directions','New axes\n3 directions']
    colors = ['#8b579c','#306b99','#4e93b3','#87b5c9']
    fig,axes = plt.subplots(2,2,figsize=(13,9),sharey='col')
    for r,event in enumerate(['onset','offset']):
        for col,metric in enumerate(['single_trial_response','mean_response_profile']):
            ax = axes[r,col]
            part = table[(table.event==event)&(table.metric==metric)&(table.condition=='pooled')]
            fitted = part[part.estimate=='full_fit'].set_index('model').loc[names].residual_r2.to_numpy()*100
            calibrated = part[part.estimate=='trial_block_readout_only'].set_index('model').loc[names].residual_r2.to_numpy()*100
            ax.bar(np.arange(4),fitted,color=colors,width=.65,label='Same-data descriptive fit')
            ax.scatter(np.arange(4),calibrated,s=45,facecolors='white',edgecolors='black',zorder=3,
                       label='Trial-block check of readout only')
            for i,value in enumerate(fitted):
                ax.annotate(f'{value:.1f}%',(i,max(value,calibrated[i])),xytext=(0,6),
                            textcoords='offset points',ha='center',fontsize=10)
            ax.axhline(0,color='black',lw=.7)
            ax.set(xticks=np.arange(4),xticklabels=labels,ylabel='Response variance explained (%)',
                   title=f'LICKING {event.upper()} · '+('single-trial curves' if col==0 else 'mean neuron × condition profiles'))
            ax.spines[['top','right']].set_visible(False)
            if r==0 and col==0: ax.legend(frameon=False,fontsize=9,loc='upper left')
    for col,metric in enumerate(['single_trial_response','mean_response_profile']):
        values=table[(table.metric==metric)&(table.condition=='pooled')].residual_r2.to_numpy()*100
        axes[0,col].set_ylim(min(-1,float(values.min())-1),max(5,float(values.max())*1.35))
    fig.suptitle(f'Old versus new embedding directions · identical licking responses\n{n_trials} paired bouts · {n_points:,} neuron–trial observations',fontsize=16)
    fig.tight_layout(rect=(.01,.15,1,.92),h_pad=3)
    fig.text(.06,.025,'Every basis predicts the same −1 to +1 s curves: square-root firing rate, centered within each neuron–trial; same condition-mean baseline.\n'
             'Old = saved neuron-598 correlation axis. New = saved onset-specific or offset-specific response axes. Equal least-squares temporal readouts.\n'
             'All directions were previously learned from this session. White dots hold out trial blocks only when fitting the readout; axes remain fixed.\n'
             'Thus neither bars nor dots independently validate axis discovery. Right panels average predictions and observations before scoring.\n'
             'Same cue-window embeddings, active-window selection, smoothing, bouts, and neurons; 5 blocked splits with overlapping support purged.',fontsize=9)
    fig.savefig(output/'old_vs_new_directions.png',dpi=180);plt.close(fig)


def run(cfg):
    response_cfg = OmegaConf.load(cfg.response_config)
    source = Path(response_cfg.output)
    output = Path(cfg.output)
    (output/'cache').mkdir(parents=True,exist_ok=True)
    points = pd.read_csv(source/'neuron_trial_scores.csv')
    trials = pd.read_csv(source/'bout_trials.csv',float_precision='round_trip')
    ti,ui = points.trial_row.to_numpy(),points.unit_index.to_numpy()
    condition = pd.Categorical(points.condition,categories=CONDITIONS).codes
    with np.load(source/'cache/trial_responses.npz') as cache:
        x = cache['embeddings'][ti,ui].astype(float)
        firing = cache['firing_hz'][:,ti,ui].astype(float)
        offsets = cache['offsets_s']
        np.testing.assert_array_equal(cache['unit_id'][ui],points.unit_id)
        np.testing.assert_array_equal(cache['stored_trial_index'][ti],points.stored_trial_index)
        np.testing.assert_array_equal(cache['cue_spikes'][ti,ui],points.cue_spikes)
    assert (points.cue_spikes>0).all()
    with np.load(cfg.old_direction) as cache:
        old = cache['coefficient'].astype(float)
    old /= np.linalg.norm(old)
    all_metrics,alignments,fold_records = [],[],[]
    full_models = {}
    splits = list(trial_splits(trials,np.arange(len(trials)),response_cfg.folds))
    with threadpool_limits(limits=response_cfg.cpu_threads):
        for e,event in enumerate(['onset','offset']):
            y = np.sqrt(firing[e]);y -= y.mean(1,keepdims=True)
            with np.load(source/f'cache/{event}_directions.npz') as cache:
                basis = cache['directions'][:,:3].copy()
                saved_fold = cache['fold_id']
                np.testing.assert_allclose(cache['target'],y,rtol=1e-6,atol=1e-6)
            basis /= np.linalg.norm(basis,axis=0)
            for j in range(3):
                a,b = x@old,x@basis[:,j]
                am,_ = group_means(a[:,None],ui*4+condition)
                bm,_ = group_means(b[:,None],ui*4+condition)
                alignments.append(dict(event=event,new_direction=j+1,coefficient_cosine=float(old@basis[:,j]),
                                       trial_score_pearson=float(np.corrcoef(a,b)[0,1]),
                                       mean_profile_score_pearson=float(np.corrcoef(am[:,0],bm[:,0])[0,1])))
            for name,directions in [('old_1',old[:,None])]+[(f'new_{k}',basis[:,:k]) for k in [1,2,3]]:
                scores = x@directions
                full = fit_mapping(scores,y,condition)
                predicted = predict_mapping(full,scores,condition)
                baseline = full[2][condition]
                for row in evaluate(y,predicted,baseline,points,condition):
                    all_metrics.append(dict(event=event,model=name,estimate='full_fit',**row))
                for key,value in zip(['temporal_coefficients','condition_score_mean','condition_response_mean'],full):
                    full_models[f'{event}_{name}_{key}'] = value
                full_models[f'{event}_{name}_embedding_directions'] = directions
                oof = np.full_like(y,np.nan);oof_base = np.full_like(y,np.nan)
                for fold,(train_trials,test_trials) in enumerate(splits):
                    train,test = np.isin(ti,train_trials),np.isin(ti,test_trials)
                    np.testing.assert_array_equal(saved_fold[test],np.full(test.sum(),fold))
                    model = fit_mapping(scores[train],y[train],condition[train])
                    oof[test] = predict_mapping(model,scores[test],condition[test])
                    oof_base[test] = model[2][condition[test]]
                    fold_records.append(dict(event=event,model=name,fold=fold,train_trials=len(train_trials),
                                             test_trials=len(test_trials),residual_r2=1-np.sum((y[test]-oof[test])**2)/np.sum((y[test]-oof_base[test])**2)))
                assert np.isfinite(oof).all()
                for row in evaluate(y,oof,oof_base,points,condition):
                    all_metrics.append(dict(event=event,model=name,estimate='trial_block_readout_only',**row))
                print(f'{event} {name}: completed matched full-fit and trial-block readout comparison',flush=True)
    table = pd.DataFrame(all_metrics)
    table.to_csv(output/'variance_comparison.csv',index=False)
    pd.DataFrame(alignments).to_csv(output/'direction_alignment.csv',index=False)
    pd.DataFrame(fold_records).to_csv(output/'readout_folds.csv',index=False)
    np.savez_compressed(output/'cache/fixed_axis_readouts.npz',offsets_s=offsets,**full_models)
    plot_comparison(output,table,len(trials),len(points))
    settings = OmegaConf.to_container(cfg,resolve=True)
    settings.update(old_direction_sha256=sha256(Path(cfg.old_direction)),
                    onset_direction_sha256=sha256(source/'cache/onset_directions.npz'),
                    offset_direction_sha256=sha256(source/'cache/offset_directions.npz'),
                    trials_sha256=sha256(source/'bout_trials.csv'),
                    readout='Unpenalized least squares; common temporal coefficients across conditions; separate condition means',
                    interpretation='Previously learned axes held fixed; trial-block check validates readout only, not axis discovery')
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    print(table[(table.condition=='pooled')&table.metric.isin(['single_trial_response','mean_response_profile'])].to_string(index=False),flush=True)
    print(pd.DataFrame(alignments).to_string(index=False),flush=True)
