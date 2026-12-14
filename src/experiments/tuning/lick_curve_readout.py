"""Window-matched multi-output ridge readouts of complete lick-correlation profiles."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.experiments.tuning.lick_timing_clusters import CONDITIONS

MODELS = ['unit_mean', 'spike_only', 'embedding_only', 'spike_features', 'embedding', 'combined']


def prepare(cfg):
    source, timing = Path(cfg.source), Path(cfg.timing_source)
    units, trials = pd.read_csv(source/'units.csv'), pd.read_csv(source/'trials.csv')
    target_units = pd.read_csv(timing/'units.csv')
    cohort = pd.read_csv(Path(cfg.cohort_source)/'neuron_umap_coordinates.csv')
    lookup = pd.Series(np.arange(len(units)), index=units.global_unit_id)
    model_rows = lookup.loc[target_units.global_unit_id].to_numpy()
    np.testing.assert_array_equal(units.iloc[model_rows].id.to_numpy(),target_units.id.to_numpy())
    with np.load(source/'cache/trained_full.npz') as cache:
        embeddings = cache['embedding'].astype(float)
        np.testing.assert_array_equal(cache['unit_indices'],np.arange(len(units)))
    embeddings /= np.linalg.norm(embeddings,axis=-1,keepdims=True)
    embeddings = embeddings.mean(axis=1)
    with np.load(source/'cache/behavior_controls.npz') as cache:
        counts = cache['rates'].transpose(0,2,1)
    with np.load(timing/'cache/profiles.npz') as cache:
        curves, peak_lag = cache['profiles'], cache['lag']
        starts, stops, lags = cache['starts'],cache['stops'],cache['lags']
    rows, vectors, controls, targets = [],[],[],[]
    times = trials.goCue_start_time.to_numpy()
    for c,condition in enumerate(CONDITIONS):
        side = 0 if condition.startswith('left') else 1
        reward = int(condition.endswith('_reward'))
        condition_trials = trials.animal_response.eq(side).to_numpy() & trials.rewarded.eq(reward).to_numpy()
        for w,(start,stop) in enumerate(zip(starts,stops)):
            selected = np.flatnonzero(condition_trials & (times>=start) & (times<stop))
            for u in cohort.loc[cohort.condition.eq(condition),'unit_index']:
                if not np.isfinite(peak_lag[c,u,w]) or not np.isfinite(curves[c,u,w]).all():
                    continue
                model_u = model_rows[u]
                local_counts = counts[selected,model_u]
                active = local_counts.sum(1)>0
                if active.sum()<cfg.minimum_active_trials:
                    continue
                vector = embeddings[selected[active],model_u].mean(0)
                # Controls use the identical active-trial input population.
                rate = local_counts[active]
                features = np.r_[rate.mean(0),np.log1p(rate).mean(0),rate.std(0),
                                  (rate==0).mean(0),np.mean(rate[:,1]/rate.sum(1)),
                                  active.mean(), (start+stop)/120]
                rows.append(dict(condition=condition,unit_index=int(u),unit_id=int(target_units.id.iloc[u]),
                                 window=w,center_min=(start+stop)/120,active_trials=int(active.sum()),
                                 condition_trials=len(selected)))
                vectors.append(vector);controls.append(features);targets.append(curves[c,u,w])
    return pd.DataFrame(rows),np.asarray(vectors),np.asarray(controls),np.asarray(targets),starts,stops,lags


def predict(x, controls, y, unit_ids, train, test, alpha):
    """Training-only unit mean plus a ridge readout of remaining curve variation."""
    global_mean = y[train].mean(0)
    means = {u:y[train[unit_ids[train]==u]].mean(0) for u in np.unique(unit_ids[train])}
    base_train = np.asarray([means[u] for u in unit_ids[train]])
    base_test = np.asarray([means.get(u,global_mean) for u in unit_ids[test]])
    results={'unit_mean':base_test}
    scaler=StandardScaler().fit(x[train])
    direct=Ridge(alpha=alpha).fit(scaler.transform(x[train]),y[train])
    results['embedding_only']=direct.predict(scaler.transform(x[test]))
    count_scaler=StandardScaler().fit(controls[train])
    count_model=Ridge(alpha=alpha).fit(count_scaler.transform(controls[train]),y[train])
    results['spike_only']=count_model.predict(count_scaler.transform(controls[test]))
    for name,features in [('spike_features',controls),('embedding',x),('combined',np.column_stack([controls,x]))]:
        scaler=StandardScaler().fit(features[train])
        ridge=Ridge(alpha=alpha).fit(scaler.transform(features[train]),y[train]-base_train)
        results[name]=base_test+ridge.predict(scaler.transform(features[test]))
    return results


def scores(actual,predicted):
    actual_shape=actual-actual.mean(1,keepdims=True)
    predicted_shape=predicted-predicted.mean(1,keepdims=True)
    sse=np.sum((actual-predicted)**2)
    shape_sse=np.sum((actual_shape-predicted_shape)**2)
    denominator=np.linalg.norm(actual_shape,axis=1)*np.linalg.norm(predicted_shape,axis=1)
    correlation=np.divide(np.sum(actual_shape*predicted_shape,axis=1),denominator,
                          out=np.full(len(actual),np.nan),where=denominator>1e-12)
    return dict(curve_r2=1-sse/np.sum((actual-actual.mean(0))**2),
                shape_r2=1-shape_sse/np.sum(actual_shape**2),
                rmse=float(np.sqrt(sse/actual.size)),median_shape_correlation=float(np.nanmedian(correlation)))


def run(cfg):
    table,x,controls,y,starts,stops,lags=prepare(cfg)
    output=Path(cfg.output);output.mkdir(exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    assert np.isfinite(x).all() and np.isfinite(controls).all() and np.isfinite(y).all()
    metrics,fold_records=[],[]
    predictions={f'{split}_{model}':np.full_like(y,np.nan) for split in ['fit','heldout'] for model in MODELS}
    table['fold']=-1
    for condition in CONDITIONS:
        indices=np.flatnonzero(table.condition.eq(condition))
        unit_ids=table.unit_id.to_numpy()
        fitted=predict(x,controls,y,unit_ids,indices,indices,cfg.ridge_alpha)
        for model in MODELS: predictions['fit_'+model][indices]=fitted[model]
        for fold,windows in enumerate(np.array_split(np.arange(len(starts)),cfg.folds)):
            test=indices[np.isin(table.window.to_numpy()[indices],windows)]
            if not len(test): continue
            low,high=starts[windows].min(),stops[windows].max()
            ws=table.window.to_numpy()[indices]
            train=indices[(stops[ws]+cfg.support_padding_s<low-cfg.support_padding_s)|
                          (starts[ws]-cfg.support_padding_s>high+cfg.support_padding_s)]
            if len(train)<50: continue
            assert not np.intersect1d(train,test).size
            estimate=predict(x,controls,y,unit_ids,train,test,cfg.ridge_alpha)
            table.loc[test,'fold']=fold
            for model in MODELS: predictions['heldout_'+model][test]=estimate[model]
            fold_records.append(dict(condition=condition,fold=fold,train_rows=len(train),test_rows=len(test),
                                     test_start_s=low,test_stop_s=high))
        for split in ['fit','heldout']:
            valid=indices[np.isfinite(predictions[split+'_embedding'][indices]).all(1)]
            for model in MODELS:
                metrics.append(dict(condition=condition,evaluation=split,model=model,rows=len(valid),
                                    units=table.unit_id.iloc[valid].nunique(),**scores(y[valid],predictions[split+'_'+model][valid])))
        print(f'{condition}: {len(indices)} unit-window curves, {table.unit_id.iloc[indices].nunique()} units',flush=True)
    metrics=pd.DataFrame(metrics)
    table.to_csv(output/'unit_windows.csv',index=False)
    metrics.to_csv(output/'readout_scores.csv',index=False)
    pd.DataFrame(fold_records).to_csv(output/'folds.csv',index=False)
    np.savez_compressed(output/'cache/curves_and_predictions.npz',observed=y,lags=lags,**predictions)
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings['method']='Full 41-bin adjusted correlation curves; 5-min windows. Mean learned 128D normalized pre/post-cue embeddings over active trials in each window. Embedding-only and spike-only ridge predict curves directly; other readouts predict residuals around training-only unit means. Held-out contiguous time blocks with overlap/support purge. Frozen embedding model trained previously on this recording: this is a readout evaluation, not independent validation of representation learning.'
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    from src.experiments.tuning.lick_curve_readout_plot import plot
    plot(output,table,metrics,y,predictions,lags)
    print(metrics.loc[metrics.evaluation.eq('heldout')].to_string(index=False),flush=True)
