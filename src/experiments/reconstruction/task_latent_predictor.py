"""Interpretable task-to-joint-latent regression with partially pooled neuron slopes."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
import torch
from omegaconf import OmegaConf

FEATURE_GROUPS = {
    'Current choice / outcome': ['right_choice','reward','choice_reward'],
    'Previous trial': ['previous_choice','previous_outcome','previous_response'],
    'Reward probabilities': ['reward_probability_difference','reward_probability_sum'],
    'Bout behavior': ['log_bout_duration','log_bout_latency'],
    'Trial timing': ['log_iti','trial_progress'],
}
FEATURES = sum(FEATURE_GROUPS.values(), [])


def trial_features(source, cfg):
    rng = np.random.default_rng(cfg.seed)
    tables = []
    for item in pd.read_csv(source/'recordings.csv').itertuples():
        table = pd.read_csv(source/'recordings'/item.session/'trials.csv')
        frame = table[['trial_row','stored_trial_index']].copy()
        frame['session'] = item.session
        frame['right_choice'] = table.animal_response.to_numpy()-.5
        frame['reward'] = table.rewarded.to_numpy()-.5
        frame['choice_reward'] = frame.right_choice*frame.reward
        frame['previous_choice'] = table.previous_right-table.previous_left
        frame['previous_outcome'] = table.previous_reward-table.previous_omission
        frame['previous_response'] = table.previous_response
        frame['reward_probability_difference'] = table.reward_probabilityR-table.reward_probabilityL
        frame['reward_probability_sum'] = table.reward_probabilityR+table.reward_probabilityL
        latency = table.onset_s-table.goCue_start_time
        if (latency < 0).any(): raise ValueError('Negative bout latency')
        frame['log_bout_duration'] = np.log1p(table.bout_duration_s)
        frame['log_bout_latency'] = np.log1p(latency)
        frame['log_iti'] = np.log1p(table.ITI_duration)
        frame['trial_progress'] = table.trial_row/(len(table)-1)
        frame['time_block'] = table.trial_row.to_numpy()//cfg.trials_per_block
        blocks = rng.permutation(frame.time_block.unique())
        held = max(1, round(.2*len(blocks)))
        assignment = {int(b):('test' if i < held else 'validation' if i < 2*held else 'train')
                      for i,b in enumerate(blocks)}
        frame['split'] = frame.time_block.map(assignment)
        tables.append(frame)
    result = pd.concat(tables, ignore_index=True)
    if not np.isfinite(result[FEATURES].to_numpy()).all(): raise ValueError('Nonfinite task features')
    return result


def residual_targets(original, frame, fit):
    """Estimate the nuisance correction only on the fitting split."""
    levels = sorted(frame.session.unique())
    indicators = (frame.session.to_numpy()[:,None] == np.array(levels)).astype(float)
    spline = SplineTransformer(n_knots=6, degree=3, knots='quantile',include_bias=False,extrapolation='linear')
    rate = np.log1p(frame.firing_rate_hz.to_numpy())[:,None]
    spline.fit(rate[fit])
    design = np.column_stack([indicators,spline.transform(rate)])
    coefficients = np.linalg.lstsq(design[fit],original[fit].astype(float),rcond=None)[0]
    residual = original-design @ coefficients
    np.testing.assert_allclose(design[fit].T @ residual[fit]/len(fit),0,atol=1e-8)
    return residual.astype(np.float32), dict(session_levels=levels,spline=spline,coefficients=coefficients)


def sufficient_statistics(x, y, neuron, fit):
    n_neurons = int(neuron.max())+1
    p,d = x.shape[1],y.shape[1]
    xmean,ymean = np.zeros((n_neurons,p)),np.zeros((n_neurons,d))
    covariance,cross = np.zeros((n_neurons,p,p)),np.zeros((n_neurons,p,d))
    counts = np.zeros(n_neurons,int)
    for unit, local in pd.Series(neuron[fit]).groupby(neuron[fit],sort=False).indices.items():
        rows = fit[local]
        xn,yn = x[rows].astype(float),y[rows].astype(float)
        xmean[unit],ymean[unit] = xn.mean(0),yn.mean(0)
        xn -= xmean[unit];yn -= ymean[unit]
        covariance[unit],cross[unit] = xn.T @ xn,xn.T @ yn
        counts[unit] = len(rows)
    if (counts < 5).any(): raise ValueError('Fewer than five fitting pairs for a neuron')
    return dict(xmean=xmean,ymean=ymean,covariance=covariance,cross=cross,counts=counts)


def fit_model(stats, shared_penalty, neuron_penalty=None):
    a,c = stats['covariance'],stats['cross']
    eye = np.eye(a.shape[-1])
    if neuron_penalty is None:
        shared = np.linalg.solve(a.sum(0)+shared_penalty*eye,c.sum(0))
        deviations = np.zeros_like(c)
    else:
        # Eliminate neuron deviations to solve the shared ridge normal equations exactly.
        inverse_a = np.linalg.solve(a+neuron_penalty*eye,a)
        inverse_c = np.linalg.solve(a+neuron_penalty*eye,c)
        shared = np.linalg.solve((a-a @ inverse_a).sum(0)+shared_penalty*eye,
                                 (c-a @ inverse_c).sum(0))
        deviations = inverse_c-inverse_a @ shared
    return dict(xmean=stats['xmean'],ymean=stats['ymean'],shared=shared,
                slopes=shared[None]+deviations,shared_penalty=shared_penalty,neuron_penalty=neuron_penalty)


def predict(model, x, neuron):
    result = np.empty((len(x),model['ymean'].shape[1]),np.float32)
    for unit,rows in pd.Series(neuron).groupby(neuron,sort=False).indices.items():
        result[rows] = model['ymean'][unit]+(x[rows]-model['xmean'][unit]) @ model['slopes'][unit]
    return result


def score(y, prediction, baseline):
    error = np.square(y.astype(float)-prediction).sum()
    denominator = np.square(y.astype(float)-baseline).sum()
    norms = np.linalg.norm(y,axis=1)*np.linalg.norm(prediction,axis=1)
    cosine = np.divide((y*prediction).sum(1),norms,out=np.full(len(y),np.nan),where=norms>1e-10)
    return dict(r2_vs_neuron_mean=1-error/denominator,latent_mse=error/y.size,median_cosine=float(np.nanmedian(cosine)))


def run(cfg):
    source,output = Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=False);(output/'checkpoints').mkdir();(output/'cache').mkdir()
    OmegaConf.save(cfg,output/'config.yaml');torch.set_num_threads(cfg.cpu_threads)
    folder = source/'latent_residualization'
    metadata = pd.read_csv(folder/'joint_coordinates.csv')
    with np.load(folder/'cache/joint_residuals.npz') as data: original = data['original']
    trials = trial_features(source,cfg)
    trials.to_csv(output/'trial_features_and_splits.csv',index=False)
    keys = ['session','trial_row','stored_trial_index']
    frame = metadata.merge(trials,on=keys,sort=False,validate='many_to_one')
    pd.testing.assert_frame_equal(frame[keys],metadata[keys])
    if frame.groupby(['session','trial_row']).split.nunique().max()!=1:raise ValueError('Trial crosses splits')
    neuron_keys = pd.MultiIndex.from_frame(frame[['session','unit_id']])
    neuron,levels = pd.factorize(neuron_keys,sort=True)
    units = pd.DataFrame(levels.tolist(),columns=['session','unit_id'])
    units = units.merge(metadata[['session','unit_id','cell_type','region','animal']].drop_duplicates(),validate='one_to_one')
    units.insert(0,'neuron_index',np.arange(len(units)))
    frame['neuron_index'] = neuron
    frame[['session','unit_id','trial_row','stored_trial_index','neuron_index','split','time_block']].to_csv(output/'pair_splits.csv',index=False)
    train,val,test = [np.flatnonzero(frame.split.eq(s)) for s in ['train','validation','test']]
    print(f'Pairs: train={len(train)}, validation={len(val)}, test={len(test)}; {len(units)} neurons',flush=True)
    features = frame[FEATURES].to_numpy(float)
    training_trials = trials.loc[trials.split.eq('train'),FEATURES].to_numpy(float)
    feature_mean,feature_scale = training_trials.mean(0),np.maximum(training_trials.std(0),1e-8)
    x = (features-feature_mean)/feature_scale
    y,nuisance = residual_targets(original,frame,train)
    stats = sufficient_statistics(x,y,neuron,train)
    baseline = stats['ymean'][neuron[val]]
    tuning=[]
    for penalty in cfg.shared_penalties:
        model = fit_model(stats,penalty)
        value = score(y[val],predict(model,x[val],neuron[val]),baseline)
        tuning.append(dict(model='Shared task effects',shared_penalty=penalty,neuron_penalty=np.nan,**value))
    shared_penalty = min(tuning,key=lambda row:row['latent_mse'])['shared_penalty']
    for penalty in cfg.neuron_penalties:
        model = fit_model(stats,shared_penalty,penalty)
        value = score(y[val],predict(model,x[val],neuron[val]),baseline)
        tuning.append(dict(model='Shared + neuron-specific',shared_penalty=shared_penalty,neuron_penalty=penalty,**value))
    neuron_penalty = min([r for r in tuning if r['model']=='Shared + neuron-specific'],key=lambda row:row['latent_mse'])['neuron_penalty']
    pd.DataFrame(tuning).to_csv(output/'validation_regularization.csv',index=False)
    print(f'Validation selected shared penalty {shared_penalty}, neuron deviation penalty {neuron_penalty}',flush=True)
    fit = np.sort(np.r_[train,val])
    fitting_trials = trials.loc[~trials.split.eq('test'),FEATURES].to_numpy(float)
    feature_mean,feature_scale = fitting_trials.mean(0),np.maximum(fitting_trials.std(0),1e-8)
    x = (features-feature_mean)/feature_scale
    y,nuisance = residual_targets(original,frame,fit)
    stats = sufficient_statistics(x,y,neuron,fit)
    baseline = stats['ymean'][neuron[test]]
    models = {'Shared task effects':fit_model(stats,shared_penalty),
              'Shared + neuron-specific':fit_model(stats,shared_penalty,neuron_penalty)}
    predictions = {'Neuron mean':baseline.astype(np.float32)}
    predictions.update({name:predict(model,x[test],neuron[test]) for name,model in models.items()})
    metrics,unit_metrics,session_metrics = [],[],[]
    for name,prediction in predictions.items():
        metrics.append(dict(model=name,points=len(test),**score(y[test],prediction,baseline)))
        for unit,rows in pd.Series(neuron[test]).groupby(neuron[test],sort=False).indices.items():
            unit_metrics.append(dict(model=name,neuron_index=unit,test_points=len(rows),**score(y[test][rows],prediction[rows],baseline[rows])))
        for session,rows in frame.iloc[test].reset_index(drop=True).groupby('session').indices.items():
            session_metrics.append(dict(model=name,session=session,test_points=len(rows),**score(y[test][rows],prediction[rows],baseline[rows])))
    metrics=pd.DataFrame(metrics);metrics.to_csv(output/'test_metrics.csv',index=False)
    pd.DataFrame(unit_metrics).merge(units,on='neuron_index').to_csv(output/'neuron_test_metrics.csv',index=False)
    pd.DataFrame(session_metrics).to_csv(output/'session_test_metrics.csv',index=False)
    print(metrics.to_string(index=False),flush=True)
    full_model=models['Shared + neuron-specific']
    full_score=metrics.set_index('model').loc['Shared + neuron-specific','r2_vs_neuron_mean']
    ablation=[]
    for group,removed in FEATURE_GROUPS.items():
        keep=[i for i,name in enumerate(FEATURES) if name not in removed]
        reduced_stats=sufficient_statistics(x[:,keep],y,neuron,fit)
        reduced=fit_model(reduced_stats,shared_penalty,neuron_penalty)
        scores=score(y[test],predict(reduced,x[test][:,keep],neuron[test]),baseline)
        ablation.append(dict(removed_group=group,loss_in_r2=full_score-scores['r2_vs_neuron_mean'],**scores))
    pd.DataFrame(ablation).to_csv(output/'feature_group_ablation.csv',index=False)
    units.to_csv(output/'neurons.csv',index=False)
    joblib.dump(dict(models=models,features=FEATURES,feature_mean=feature_mean,feature_scale=feature_scale,
                     nuisance=nuisance,neurons=units,config=OmegaConf.to_container(cfg)),output/'checkpoints/task_latent_predictor.joblib')
    np.savez_compressed(output/'cache/held_out_latents.npz',point_index=test,target=y[test],baseline=baseline,
                        shared=predictions['Shared task effects'],neuron_specific=predictions['Shared + neuron-specific'])
    saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    weight=saved['model']['decoder.4.weight'].numpy()
    from src.experiments.reconstruction.task_latent_predictor_plots import plot
    plot(output,metrics,pd.DataFrame(unit_metrics),pd.DataFrame(session_metrics),pd.DataFrame(ablation),
         units,full_model,feature_scale,weight,FEATURES)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\nTargets: original 256D joint features, residualized for session offsets + cubic log1p(FR) spline (6 quantile knots).\n'
        'Nuisance fit uses training only during validation, then train+validation for the final test. No test-target data fit the correction.\n'
        'Same 96,373 >1-spike neuron-trial pairs as previous analyses; no neighbor averaging of targets in this first readout.\n'
        'Per session, contiguous 20-selected-trial blocks randomly assigned ~60% train,20% validation,20% test, seed42. All neurons of a trial share its split.\n'
        'Feature scaling uses unique fitting trials, not neuron-repeated rows. Means/intercepts are neuron-specific and unpenalized.\n'
        'Objective: sum squared latent errors + shared_penalty*||B||² + neuron_penalty*sum||D_n||². Slopes are B+D_n. Exact Schur-complement solution.\n'
        f'Shared ridge strength selected on validation first; neuron deviation strength selected next. Final penalties: {shared_penalty}, {neuron_penalty}.\n'
        'Final models refit train+validation; test used once for reporting. Feature-group ablations refit without each group using the selected penalties.\n'
        'R² versus neuron mean = 1 - SSE(model)/SSE(fitting neuron mean) on test; measures task-explained variation beyond neuron identity.\n'
        'Cosine scores are also saved but can remain high for a mean-only model because of neuron-specific offsets.\n'
        'Features: right choice ±.5, reward ±.5, product interaction, prior choice R-L, prior reward-omission, prior response indicator,\n'
        'reward probability R-L and sum, log1p(bout duration), log1p(bout latency after cue), log1p(ITI duration), trial progress 0..1.\n'
        'Current outcome and bout duration are retrospective explanatory variables, not pretrial forecasts. Bout timing was an input to the reconstruction encoder.\n'
        'Decoder effects are W times latent coefficient shifts: signed changes in model-normalized response units, not reconstructed absolute firing rates.\n'
        'The reconstruction/NuCLR model was already trained on these recordings. This split validates only the task readout, not representation learning or unseen-session generalization.\n'
        'Residualization conditions target on measured trial FR; FR is not a predictor. Coefficients are conditional associations, not causal effects.\n')
    print(f'Saved: {output}',flush=True)
