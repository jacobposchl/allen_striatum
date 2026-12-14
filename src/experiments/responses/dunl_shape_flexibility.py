"""Individual shape variability beyond matched spike noise, with trial-type annotations."""
import hashlib
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from scipy.stats import false_discovery_control, spearmanr
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters
from src.models.dunl_response import load_reference, make_model
from src.experiments.responses.dunl_shape_states import infer, normalize_shapes, adjacent_pairs
from src.experiments.responses.dunl_shape_biology import full_curve_statistics, unit_group_comparison


def shape_variability(shapes, valid, unit, pairs, n_units):
    """Mean pairwise correlation distance, and distance between successive observed trials."""
    result=np.full((n_units,4),np.nan)
    for index in range(n_units):
        rows=np.flatnonzero((unit==index)&valid)
        if len(rows)>1:
            result[index,0]=len(rows)/(len(rows)-1)*(1-np.sum(shapes[rows].mean(axis=0)**2))
        for half in range(2):
            selection=rows[half::2]
            if len(selection)>1:
                result[index,half+2]=len(selection)/(len(selection)-1)*(1-np.sum(shapes[selection].mean(axis=0)**2))
    left,right=pairs
    usable=valid[left]&valid[right]
    distance=1-np.sum(shapes[left[usable]]*shapes[right[usable]],axis=1)
    total=np.bincount(unit[left[usable]],weights=distance,minlength=n_units)
    count=np.bincount(unit[left[usable]],minlength=n_units)
    result[:,1]=np.divide(total,count,out=np.full(n_units,np.nan),where=count>0)
    return result


def choice_association(meta, shapes, cfg, rng, contrast="choice"):
    """Full-curve choice association conditional on outcome and local trial block."""
    results=[]
    allowed=['Reward','Omission'] if contrast=='choice' else ['Reward','Omission','No response']
    for recording, data in meta[meta.condition.isin(allowed)].groupby('recording_file'):
        trial=data.drop_duplicates('source_trial_row').sort_values('source_trial_row')
        units=np.sort(data.unit_index.unique())
        rows=data.pivot(index='unit_index',columns='source_trial_row',values='test_row').reindex(
            index=units,columns=trial.source_trial_row).to_numpy(dtype=int)
        labels=meta['shape'].to_numpy()[rows]
        valid=(labels>0).astype(float)
        right=(trial.choice.eq('Right') if contrast=='choice' else trial.condition.ne('No response')).to_numpy(float)
        strata=(pd.factorize(pd.MultiIndex.from_arrays([trial.source_trial_row//cfg.trial_block_size,trial.condition]))[0]
                if contrast=='choice' else (trial.source_trial_row//cfg.trial_block_size).to_numpy())
        assignments=np.tile(right[:,None],(1,cfg.choice_permutations+1))
        for value in np.unique(strata):
            selected=np.flatnonzero(strata==value)
            for rep in range(1,cfg.choice_permutations+1):
                assignments[selected,rep]=rng.permutation(right[selected])
        magnitudes=full_curve_statistics(shapes[rows]*np.sqrt(shapes.shape[-1]),valid,assignments,strata)
        eligible=((valid@right>=cfg.minimum_trials_per_condition)&
                  (valid@(1-right)>=cfg.minimum_trials_per_condition)&np.isfinite(magnitudes).all(axis=1))
        p=(1+np.sum(magnitudes[:,1:]>=magnitudes[:,:1],axis=1))/(cfg.choice_permutations+1)
        results.extend(dict(unit_index=i,choice_shape_distance=m[0],choice_shuffle_distance=m[1:].mean(),choice_p=prob)
                       for i,m,prob in zip(units[eligible],magnitudes[eligible],p[eligible]))
    result=pd.DataFrame(results)
    result['choice_q']=false_discovery_control(result.choice_p.to_numpy())
    if contrast!='choice':
        result=result.rename(columns={c:c.replace('choice','response') for c in result.columns})
    return result


def transitions(meta, shapes, pairs, output):
    left,right=pairs
    valid=(meta['shape'].to_numpy()[left]>0)&(meta['shape'].to_numpy()[right]>0)
    left,right=left[valid],right[valid]
    a,b=meta.iloc[left],meta.iloc[right]
    events=pd.DataFrame(dict(unit_index=a.unit_index.to_numpy(),from_trial=a.source_trial_row.to_numpy(),
        to_trial=b.source_trial_row.to_numpy(),from_shape=a['shape'].to_numpy(),to_shape=b['shape'].to_numpy(),
        from_outcome=a.condition.to_numpy(),to_outcome=b.condition.to_numpy(),
        from_choice=a.choice.to_numpy(),to_choice=b.choice.to_numpy(),
        shape_change=1-np.sum(shapes[left]*shapes[right],axis=1)))
    events['switched_family']=events.from_shape!=events.to_shape
    events['choice_changed']=events.from_choice!=events.to_choice
    events.to_csv(output/'trial_transitions.csv',index=False)
    summary=events.groupby('unit_index').agg(transitions=('shape_change','size'),
        family_switch_fraction=('switched_family','mean'),adjacent_shape_change=('shape_change','mean'))
    same=events[~events.switched_family].groupby('unit_index').shape_change.sum()
    summary['within_family_share_of_change']=same.reindex(summary.index,fill_value=0)/events.groupby('unit_index').shape_change.sum()
    matrix=events.groupby(['unit_index','from_shape','to_shape']).size().rename('count').reset_index()
    matrix['probability']=matrix['count']/matrix.groupby(['unit_index','from_shape'])['count'].transform('sum')
    matrix.to_csv(output/'unit_transition_probabilities.csv',index=False)
    return events,summary


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    rng=np.random.default_rng(cfg.seed)
    output,cache=resolve(cfg.output),resolve(cfg.cache)
    output.mkdir(parents=True,exist_ok=True);cache.mkdir(parents=True,exist_ok=True)
    source_cfg=OmegaConf.load(resolve(cfg.source)/'config.yaml')
    cfg.unit_filters=load_unit_filters()
    if OmegaConf.to_container(source_cfg.unit_filters)!=load_unit_filters():
        raise ValueError('Source cohort uses different unit filters')
    saved=np.load(resolve(cfg.reconstructions))
    if str(saved['fingerprint'])!=source_cfg.resolved.source_fingerprint:
        raise ValueError('Reconstruction cache does not match source analysis')
    unit_table=pd.read_csv(resolve(cfg.source)/'neuron_repertoires.csv')
    meta=pd.read_csv(resolve(cfg.source)/'trial_shapes.csv')
    selected=np.flatnonzero(meta.split=='test')
    counts,rates=saved['counts'][selected],saved['rates'][selected]
    times=saved['times']
    meta=meta.iloc[selected].reset_index(drop=True)
    meta['test_row']=np.arange(len(meta))
    meta=meta.merge(unit_table[['unit_index','animal','recording_file','label','ccf_acronym']],on='unit_index',validate='many_to_one')
    behavior=pd.read_csv(resolve(cfg.biology)/'behavior_trials.csv').drop(columns='goCue_start_time')
    meta=meta.merge(behavior,on=['recording_file','source_trial_row'],validate='many_to_one').sort_values('test_row').reset_index(drop=True)
    if len(meta)!=len(rates):
        raise ValueError('Behavior annotations changed the reconstruction row alignment')
    unit=meta.unit_index.to_numpy()
    shapes,norm=normalize_shapes(rates)
    valid=(meta['shape'].to_numpy()>0)&(norm>=1e-7)
    pairs=adjacent_pairs(meta,5.5)
    n_units=len(unit_table)
    observed=shape_variability(shapes,valid,unit,pairs,n_units)
    cfg.resolved=dict(source_fingerprint=str(saved['fingerprint']),window_s=[-.5,5.],bin_size_s=.05,
        ranking='Mean pairwise correlation distance of normalized reconstructed shapes minus fixed-shape noise expectation',
        normalization='Remove each trial temporal mean and divide by L2 norm; amplitude and offset removed',
        noise_control='Fixed test-neuron mean PSTH smoothed 100 ms; actual trial spike totals; frozen DUNL inference; 32 multinomial repeats',
        scope='Frozen test trials; no model retraining; original two shape families unchanged',
        choice_test='Within neuron; choice permutations shared across neurons within outcome and 20-trial block; separate per-neuron FDR; chosen-side value is not separated from choice',
        response_test='Response versus no recorded response; shared trial permutations within 20-trial block; per-neuron FDR',
        rank_eligibility='At least 20 assigned test trials; no firing-rate filter',
        transitions='Consecutive source trials with nonoverlapping response windows',
        half_check='Interleaved assigned trials; descriptive rank consistency, not independent replication')
    fingerprint=hashlib.sha256((str(saved['fingerprint'])+str(cfg.seed)+str(cfg.noise_repeats)+'continuous_variability_v1').encode()).hexdigest()
    path=cache/'fixed_shape_variability.npz'
    if path.exists() and str(np.load(path)['fingerprint'])==fingerprint:
        null=np.load(path)['null']
        print('Loaded matching continuous-shape noise controls.',flush=True)
    else:
        model_cfg=OmegaConf.load(resolve(cfg.model)/'config.yaml')
        checkpoint=torch.load(resolve(cfg.model)/'model.pt',map_location='cuda',weights_only=True)
        reference=load_reference(resolve(model_cfg.reference_root)/'model.py',model_cfg.reference_sha256)
        model=make_model(reference,**checkpoint['spec'],cfg=model_cfg,device='cuda')
        model.load_state_dict(checkpoint['state_dict']);model.eval()
        background=checkpoint['background'].to('cuda')
        rows=[np.flatnonzero(unit==i) for i in range(n_units)]
        totals=counts.sum(axis=1).astype(int)
        probabilities=np.maximum(gaussian_filter1d(np.stack([counts[r].mean(axis=0) for r in rows]),2.,axis=1),1e-12)
        probabilities/=probabilities.sum(axis=1,keepdims=True)
        null=[]
        for rep in range(cfg.noise_repeats):
            simulated=np.empty_like(counts)
            for i,r in enumerate(rows):
                simulated[r]=rng.multinomial(totals[r],probabilities[i]/probabilities[i].sum())
            reconstruction=infer(model,simulated,unit,background,cfg.batch_size)
            simulated_shapes,simulated_norm=normalize_shapes(reconstruction)
            null.append(shape_variability(simulated_shapes,(totals>0)&(simulated_norm>=1e-7),unit,pairs,n_units))
            if (rep+1)%4==0:
                print(f'Continuous-shape noise controls: {rep+1}/{cfg.noise_repeats}',flush=True)
        null=np.asarray(null)
        np.savez_compressed(path,null=null,fingerprint=fingerprint)
    table=unit_table.copy()
    table['shape_variability']=observed[:,0]
    table['fixed_shape_noise_variability']=np.nanmean(null[:,:,0],axis=0)
    table['excess_shape_variability']=observed[:,0]-table.fixed_shape_noise_variability
    table['null_variability_975']=np.nanquantile(null[:,:,0],.975,axis=0)
    table['adjacent_excess_change']=observed[:,1]-np.nanmean(null[:,:,1],axis=0)
    for half in range(2):
        table[f'half_{half+1}_excess']=observed[:,half+2]-np.nanmean(null[:,:,half+2],axis=0)
    table['mean_rate_hz']=np.array([counts[unit==i].mean()/.05 for i in range(n_units)])
    eligible=table.assigned_trials>=cfg.minimum_assigned_trials
    table['variability_rank']=table.excess_shape_variability.where(eligible).rank(ascending=False,method='first')
    biology=pd.read_csv(resolve(cfg.biology)/'neuron_biology.csv')
    new_columns=[col for col in biology if col not in table]+['unit_index']
    table=table.merge(biology[new_columns],on='unit_index',how='left',validate='one_to_one')
    print('Testing full-curve associations with left versus right choice.',flush=True)
    # Independent RNG makes results identical whether noise controls are cached or recomputed.
    choice=choice_association(meta,shapes,cfg,np.random.default_rng(cfg.seed+1))
    table=table.merge(choice,on='unit_index',how='left',validate='one_to_one')
    print('Testing response versus no-response curve differences within local trial blocks.',flush=True)
    response=choice_association(meta,shapes,cfg,np.random.default_rng(cfg.seed+2),contrast='response')
    table=table.merge(response,on='unit_index',how='left',validate='one_to_one')
    quality=pd.read_csv(resolve(OmegaConf.load(resolve(cfg.model)/'config.yaml').source)/'units.csv')
    table=table.merge(quality[['unit_index','decoder_label','drift_ptp']],on='unit_index',validate='one_to_one')
    events,transition_summary=transitions(meta,shapes,pairs,output)
    table=table.merge(transition_summary.reset_index(),on='unit_index',how='left',validate='one_to_one')
    table=table.sort_values('variability_rank',na_position='last')
    table.to_csv(output/'ranked_neurons.csv',index=False)
    condition_rows=[]
    for field in ['condition','choice']:
        for (index,condition),group in meta[meta['shape']>0].groupby(['unit_index',field]):
            r=group.test_row.to_numpy()
            condition_rows.append(dict(unit_index=index,variable=field,condition=condition,trials=len(r),
                early_rise_fraction=group['shape'].eq(2).mean(),
                normalized_peak_time_s=times[np.argmax(shapes[r].mean(axis=0))]))
    pd.DataFrame(condition_rows).to_csv(output/'unit_trial_type_preferences.csv',index=False)
    top=table[table.variability_rank.notna()].head(int(eligible.sum()//4))
    selected_ids=set(top.unit_index)
    table['top_quartile']=table.unit_index.isin(selected_ids)
    rows=[]
    for field in ['label','ccf_acronym','animal']:
        for name,group in table.groupby(field):
            rows.append(dict(grouping=field,group=name,units=len(group),top_quartile_units=group.top_quartile.sum(),
                top_quartile_fraction=group.top_quartile.mean(),median_excess=group.excess_shape_variability.median(),
                outcome_tested=group.shape_outcome_q.notna().sum(),outcome_related=(group.shape_outcome_q<.05).sum(),
                choice_tested=group.choice_q.notna().sum(),choice_related=(group.choice_q<.05).sum(),
                response_tested=group.response_q.notna().sum(),response_related=(group.response_q<.05).sum()))
    pd.DataFrame(rows).to_csv(output/'group_patterns.csv',index=False)
    transition_by_type=events[events.unit_index.isin(selected_ids)].groupby(
        ['unit_index','from_outcome','to_outcome','from_shape']).agg(pairs=('to_shape','size'),
            next_rise_fraction=('to_shape',lambda v:v.eq(2).mean()),switch_fraction=('switched_family','mean')).reset_index()
    transition_by_type.to_csv(output/'variable_neuron_outcome_transitions.csv',index=False)
    matched=table[table.variability_rank.notna()].copy()
    matched['balanced_rise_fraction']=matched.excess_shape_variability
    comparison_rows,animal_rows=[],[]
    for field,positive,negative,adjustment in [('label','D2','D1','ccf_acronym'),('ccf_acronym','CP','ACB','label')]:
        result,animals,_=unit_group_comparison(matched,field,positive,negative,adjustment,
            OmegaConf.create({'permutations':cfg.group_permutations}),np.random.default_rng(81))
        result['effect_correlation_distance']=result.pop('effect_pp')/100
        result['matching']=f'recording + {adjustment}; equal animals; excess full-shape variability'
        comparison_rows.append(result);animal_rows.append(animals)
    comparisons=pd.DataFrame(comparison_rows)
    comparisons['q']=false_discovery_control(comparisons.permutation_p.to_numpy())
    comparisons.to_csv(output/'matched_variability_comparisons.csv',index=False)
    pd.concat(animal_rows).to_csv(output/'animal_variability_contrasts.csv',index=False)
    summary=dict(rankable_units=int(eligible.sum()),median_excess=float(table.excess_shape_variability.median()),
        half_rank_correlation=float(spearmanr(table.half_1_excess,table.half_2_excess,nan_policy='omit').statistic),
        top_quartile_units=len(top),top_quartile_outcome_related=int((top.shape_outcome_q<.05).sum()),
        top_quartile_outcome_tested=int(top.shape_outcome_q.notna().sum()),
        top_quartile_choice_related=int((top.choice_q<.05).sum()),top_quartile_choice_tested=int(top.choice_q.notna().sum()),
        all_choice_related=int((table.choice_q<.05).sum()),all_choice_tested=int(table.choice_q.notna().sum()),
        all_response_related=int((table.response_q<.05).sum()),all_response_tested=int(table.response_q.notna().sum()),
        top_quartile_response_related=int((top.response_q<.05).sum()),top_quartile_response_tested=int(top.response_q.notna().sum()),
        top_quartile_median_family_switch_fraction=float(top.family_switch_fraction.median()),
        top_quartile_median_within_family_change_share=float(top.within_family_share_of_change.median()))
    cfg.resolved.summary=summary
    OmegaConf.save(cfg,output/'config.yaml')
    print(summary,flush=True)
    print(table.head(12)[['unit_index','label','ccf_acronym','animal','excess_shape_variability','family_switch_fraction','shape_outcome_q','choice_q']].to_string(index=False),flush=True)
    from src.experiments.responses.dunl_shape_flexibility_plot import draw
    draw(cfg,meta,shapes,times,table,events,output)
