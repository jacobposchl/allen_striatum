"""Observed-shape checks for existing full-space nearest-neighbor neighborhoods."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import response_masks
from src.experiments.reconstruction.joint_neighbor_response_plots import plot_examples, plot_summary


def correlations(anchor, curves, mask=None):
    if mask is not None:
        anchor,curves=anchor[mask],curves[:,mask]
    a=anchor-anchor.mean()
    b=curves-curves.mean(1,keepdims=True)
    denominator=np.sqrt(np.sum(a*a)*np.sum(b*b,axis=1))
    return np.divide(b@a,denominator,out=np.full(len(curves),np.nan),where=denominator>1e-12)


def balanced_sample(candidates,neurons,limit,rng):
    """Cycle through neurons so prolific units do not dominate the anchor sample."""
    groups=[list(rng.permutation(candidates[neurons[candidates]==unit])) for unit in rng.permutation(np.unique(neurons[candidates]))]
    result=[]
    while groups and len(result)<limit:
        for group in groups:
            if len(result)==limit:break
            result.append(group.pop())
        groups=[group for group in groups if group]
    return np.array(result,dtype=int)


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint=load_checkpoint(source/'checkpoint_best.pt')
    directory=source/'recordings'/checkpoint['recording']
    trials,units=pd.read_csv(directory/'trials.csv'),pd.read_csv(directory/'units.csv')
    identity,states=assemble_latents(source,checkpoint,trials,units)
    joint,predicted=decoder_features(checkpoint,identity,states,cfg)
    n_trials,n_units=joint.shape[:2]
    values=joint.reshape(-1,joint.shape[-1])
    with np.load(source/'joint_neighbor_identity_k10/cache/nearest_neighbors.npz') as cache:
        np.testing.assert_array_equal(cache['unit_ids'],units.id)
        np.testing.assert_array_equal(cache['trial_indices'],trials.stored_trial_index)
        if int(cache['checkpoint_epoch'])!=checkpoint['epoch']:
            raise ValueError('Neighbor cache uses a different model checkpoint.')
        neighbors,distances=cache['indices'],cache['distances']
    if neighbors.shape!=(len(values),10) or np.any(neighbors==np.arange(len(values))[:,None]):
        raise ValueError('Invalid neighbor cache.')
    data=checkpoint['config']['data']
    dt=float(data['response_bin_s']);factor=round(dt/data['bin_size_s'])
    with np.load(source/'cache'/f'{checkpoint["recording"]}.npz') as cache:
        counts=cache['counts'].reshape(n_trials,n_units,-1,factor).sum(-1).astype(float)
    observed=counts.reshape(len(values),-1)
    decoded=predicted.reshape(observed.shape).astype(float)
    spikes=observed.sum(1).astype(int)
    neuron=np.tile(np.arange(n_units),n_trials)
    trial=np.repeat(np.arange(n_trials),n_units)
    condition=trials.condition.to_numpy()[trial]
    split=trials.split.to_numpy()[trial]
    region=units.ccf_acronym.to_numpy()[neuron]
    minutes=trials.onset_s.to_numpy()[trial]/60
    spike_group=np.select([spikes==0,spikes<=cfg.low_max_spikes,spikes<=cfg.medium_max_spikes],[0,1,2],default=3)
    same_count=(neuron[neighbors]==neuron[:,None]).sum(1)
    neighborhood=np.select([same_count>=cfg.same_neuron_minimum,10-same_count>=cfg.different_neuron_minimum],['same','different'],default='mixed')
    # Recreate the fixed validation mask; only validation anchors are evaluated on hidden bins.
    original=checkpoint['config']
    hidden=response_masks(counts.shape,original['masking']['fraction'],original['masking']['block_bins'],original['seed']+10000).numpy().reshape(observed.shape)
    rng=np.random.default_rng(int(cfg.seed))
    sampled=[];examples=[];used=set();inventory=[]
    for number,rate in enumerate(['low','medium','high'],1):
        for kind in ['same','different']:
            pool=np.flatnonzero((split=='validation')&(spike_group==number)&(neighborhood==kind))
            selected=balanced_sample(pool,neuron,int(cfg.anchors_per_group),rng)
            inventory.append(dict(rate_group=rate,neighborhood=kind,eligible_anchors=len(pool),sampled_anchors=len(selected),sampled_neurons=len(np.unique(neuron[selected]))))
            sampled.extend((int(a),rate,kind) for a in selected)
            anchor=next(int(a) for a in selected if neuron[a] not in used)
            used.add(neuron[anchor]);examples.append((anchor,rate,kind))
    # Independent direct-distance verification for all six displayed neighborhoods.
    double=values.astype(float)
    for anchor,_,_ in examples:
        exact=np.linalg.norm(double-double[anchor],axis=1);exact[anchor]=np.inf
        threshold=np.partition(exact,9)[9]
        if exact[neighbors[anchor]].max()>threshold+1e-5:
            raise ValueError('Cached neighborhood no longer matches the joint representation.')
        np.testing.assert_allclose(exact[neighbors[anchor]],distances[anchor],rtol=1e-4,atol=1e-5)
    del double
    # Candidate lists preserve neighbor condition, activity stratum, region and training split.
    candidate_frame=pd.DataFrame(dict(condition=condition,spike_group=spike_group,region=region,split=split))
    candidate_pools=candidate_frame.groupby(list(candidate_frame.columns),sort=False).indices
    gap_edges=np.array(cfg.time_gap_edges_min,float)
    records=[]
    for counter,(anchor,rate,kind) in enumerate(sampled):
        nearest=neighbors[anchor]
        observed_r=correlations(observed[anchor],observed[nearest])
        decoded_r=correlations(decoded[anchor],decoded[nearest])
        mask=hidden[anchor]
        hidden_r=correlations(observed[anchor],observed[nearest],mask) if mask.sum()>=cfg.minimum_hidden_bins else np.full(10,np.nan)
        for rank,near in enumerate(nearest):
            candidates=candidate_pools[(condition[near],spike_group[near],region[near],split[near])]
            is_same_neuron=neuron[near]==neuron[anchor]
            is_same_trial=trial[near]==trial[anchor]
            valid=(neuron[candidates]==neuron[anchor]) if is_same_neuron else (neuron[candidates]!=neuron[anchor])
            valid&=(trial[candidates]==trial[anchor]) if is_same_trial else (trial[candidates]!=trial[anchor])
            gap=abs(minutes[near]-minutes[anchor])
            bin_id=np.searchsorted(gap_edges,gap,side='right')-1
            candidate_gap=abs(minutes[candidates]-minutes[anchor])
            valid&=(candidate_gap>=gap_edges[bin_id])&(candidate_gap<gap_edges[bin_id+1])
            valid&=~np.isin(candidates,np.r_[anchor,nearest])
            candidates=candidates[valid]
            control=rng.choice(candidates,min(len(candidates),int(cfg.controls_per_neighbor)),replace=False)
            for metric,near_r,curves,common_mask in [('observed_full',observed_r[rank],observed,None),
                ('reconstructed',decoded_r[rank],decoded,None),('observed_anchor_hidden',hidden_r[rank],observed,mask)]:
                random_r=correlations(curves[anchor],curves[control],common_mask) if len(control) and (common_mask is None or mask.sum()>=cfg.minimum_hidden_bins) else np.array([])
                random_r=random_r[np.isfinite(random_r)]
                records.append(dict(anchor_index=anchor,unit_id=int(units.iloc[neuron[anchor]].id),
                    trial_index=int(trials.iloc[trial[anchor]].stored_trial_index),rate_group=rate,neighborhood=kind,
                    neighbor_rank=rank+1,neighbor_index=int(near),same_neuron=is_same_neuron,same_trial=is_same_trial,
                    metric=metric,nearest_r=near_r,control_r=random_r.mean() if len(random_r) else np.nan,
                    available_controls=len(candidates),scored_controls=len(random_r)))
        if (counter+1)%100==0:print(f'Compared {counter+1}/{len(sampled)} held-out anchors.',flush=True)
    pairs=pd.DataFrame(records)
    paired=pairs[np.isfinite(pairs.nearest_r)&np.isfinite(pairs.control_r)].copy()
    paired['difference']=paired.nearest_r-paired.control_r
    anchors=paired.groupby(['anchor_index','unit_id','rate_group','neighborhood','metric']).agg(
        nearest_r=('nearest_r','mean'),control_r=('control_r','mean'),difference=('difference','mean'),supported_neighbors=('neighbor_index','size')).reset_index()
    summary=anchors.groupby(['rate_group','neighborhood','metric']).agg(anchors=('anchor_index','size'),neurons=('unit_id','nunique'),
        median_nearest_r=('nearest_r','median'),median_control_r=('control_r','median'),median_gain=('difference','median'),
        fraction_improved=('difference',lambda x:np.mean(x>0))).reset_index()
    display_cases=[(a,rate,kind,neighbors[a],distances[a]) for a,rate,kind in examples]
    anchor=next(a for a,rate,kind in examples if rate=='medium' and kind=='different')
    exact=np.linalg.norm(values.astype(float)-values[anchor].astype(float),axis=1)
    exact[(neuron==neuron[anchor])|(trial==trial[anchor])]=np.inf
    restricted=np.argsort(exact,kind='stable')[:10]
    if not np.isfinite(exact[restricted]).all():
        raise ValueError('Insufficient different-neuron/different-trial neighbors.')
    display_cases.append((anchor,'medium','different_neuron_and_trial',restricted,exact[restricted]))
    example_rows=[];curve_rows=[]
    time=data['response_start_s']+(np.arange(observed.shape[1])+.5)*dt
    for number,(anchor,rate,kind,near_indices,near_distances) in enumerate(display_cases,1):
        selected=np.r_[anchor,near_indices]
        obs_r=correlations(observed[anchor],observed[selected]);dec_r=correlations(decoded[anchor],decoded[selected])
        for rank,index in enumerate(selected):
            t,n=trial[index],neuron[index]
            example_rows.append(dict(example=number,rate_group=rate,neighborhood=kind,rank=rank,point_index=int(index),
                unit_id=int(units.iloc[n].id),region=region[index],cell_type=units.iloc[n].label,
                trial_index=int(trials.iloc[t].stored_trial_index),condition=condition[index],split=split[index],
                recording_minute=minutes[index],bout_duration_s=trials.iloc[t].bout_duration_s,
                spikes=spikes[index],mean_hz=spikes[index]/(data['response_stop_s']-data['response_start_s']),
                same_neuron=neuron[index]==neuron[anchor],same_trial=trial[index]==trial[anchor],
                latent_distance=0 if rank==0 else float(near_distances[rank-1]),observed_shape_r=obs_r[rank],decoded_shape_r=dec_r[rank]))
            curve_rows.append(pd.DataFrame(dict(example=number,rank=rank,time_s=time,observed_count=observed[index],decoded_normalized=decoded[index])))
    metadata=pd.DataFrame(example_rows);curves=pd.concat(curve_rows,ignore_index=True)
    cfg.method=('Original non-repulsion 256D joint neuron-trial vectors; all 318 CP/ACB neurons and 523 trials in the existing exact Euclidean k=10 search. '
        'Only validation trials used as anchors. All trials eligible as neighbors. Low=1–5, medium=6–20, high=>20 observed spikes in -0.5 to +3s; '
        'zero-spike anchors omitted because shape is undefined. Same-neuron neighborhoods have >=8/10 same; different-neuron neighborhoods >=6/10 different. '
        '100 anchors per group sampled by cycling through neurons. Display examples are seeded selections without filtering on response agreement. '
        'Example7 repeats the medium/different anchor with a constrained exact search excluding its neuron and trial; excluded from the original-k10 summary. '
        'Controls match neighbor activity stratum, condition, region, split, same-neuron status, same-trial status, and recording-time-gap bin. '
        'Controls exclude anchor and its top10. Five sampled controls maximum per neighbor; absent/constant controls omitted from paired scores. '
        'Pearson curve correlation removes each curve mean and scale. 100ms bins; no smoothing or trial averaging. '
        'Hidden score uses only anchor validation-hidden bins, at least6; neighbor bins are not required hidden. '
        'Curves plotted independently row-z-scored; constant observed curves are undefined. '
        'Reconstruction shape agreement is structurally encouraged by the common decoder; observed agreement is a separate check. '
        'This is descriptive within-recording validation, not independent animals or newly trained-model generalization.')
    OmegaConf.save(cfg,output/'config.yaml')
    pd.DataFrame(inventory).to_csv(output/'sampling_inventory.csv',index=False)
    pairs.to_csv(output/'neighbor_control_comparisons.csv',index=False)
    anchors.to_csv(output/'anchor_scores.csv',index=False)
    summary.to_csv(output/'summary.csv',index=False)
    metadata.to_csv(output/'example_neighbors.csv',index=False)
    curves.to_csv(output/'example_curves.csv',index=False)
    plot_examples(metadata,curves,output,cfg)
    plot_summary(summary,output,cfg)
    print(summary.round(3).to_string(index=False),flush=True)
    print(metadata[metadata['rank'].eq(0)][['example','rate_group','neighborhood','unit_id','trial_index','spikes']].to_string(index=False),flush=True)
