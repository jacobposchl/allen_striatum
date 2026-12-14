"""Time-matched block recurrence with cross-fitted behavioral adjustment."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.probability_recurrence_plots import plot_results


def adjust_behavior(values,trials,groups,alpha):
    """Remove outcome × duration trends using fits that exclude the entire target block."""
    duration=np.log1p(trials.bout_duration_s.to_numpy())
    reward=trials.condition.str.endswith('reward').to_numpy(float)
    features=np.column_stack([reward,duration,duration**2,reward*duration,reward*duration**2])
    flat=values.reshape(len(values),-1).astype(float)
    residual=np.empty_like(flat)
    for block in np.unique(groups):
        train,test=groups!=block,groups==block
        mean,scale=features[train].mean(0),features[train].std(0)
        scale=np.maximum(scale,1e-8)
        x=(features[train]-mean)/scale
        target_mean=flat[train].mean(0)
        weights=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(flat[train]-target_mean))
        residual[test]=flat[test]-(((features[test]-mean)/scale)@weights+target_mean)
    if not np.isfinite(residual).all():
        raise ValueError('Nonfinite behavior-adjusted representation.')
    return residual


def block_pairs(blocks,cfg):
    rows=[]
    for i,j in combinations(range(len(blocks)),2):
        a,b=blocks.iloc[i],blocks.iloc[j]
        gap=b.minute-a.minute
        if gap<float(cfg.minimum_separation_min) or b.block-a.block<2:
            continue
        rows.append(dict(i=i,j=j,separation=gap,midpoint=(a.minute+b.minute)/2,
            inverse_support=1/a.trials+1/b.trials,other_probability_gap=abs(a.other_probability-b.other_probability)))
    pairs=pd.DataFrame(rows)
    separation=abs(pairs.separation.to_numpy()[:,None]-pairs.separation.to_numpy()[None,:])
    midpoint=abs(pairs.midpoint.to_numpy()[:,None]-pairs.midpoint.to_numpy()[None,:])
    compatible=(separation<=cfg.separation_caliper_min)&(midpoint<=cfg.midpoint_caliper_min)
    np.fill_diagonal(compatible,False)
    # Favor controls with similar centroid precision and the other spout's probability contrast.
    support=abs(np.log(pairs.inverse_support.to_numpy()[:,None]/pairs.inverse_support.to_numpy()[None,:]))
    other=abs(pairs.other_probability_gap.to_numpy()[:,None]-pairs.other_probability_gap.to_numpy()[None,:])/.6
    cost=(separation/cfg.separation_caliper_min)**2+(midpoint/cfg.midpoint_caliper_min)**2+support**2+other**2
    cost[~compatible]=np.inf
    return pairs,cost


def matched_effect(labels,distances,pairs,cost,controls,details=False):
    same=labels[pairs.i.to_numpy()]==labels[pairs.j.to_numpy()]
    rows=[]
    for anchor in np.flatnonzero(same):
        valid=np.flatnonzero(~same & np.isfinite(cost[anchor]))
        valid=valid[np.argsort(cost[anchor,valid])[:controls]]
        if len(valid):
            reference=distances[valid].mean()
            rows.append(dict(pair_index=anchor,same_distance=distances[anchor],different_distance=reference,
                difference=reference-distances[anchor],control_pairs=','.join(map(str,valid))))
    if not rows:
        return (np.nan,pd.DataFrame()) if details else np.nan
    frame=pd.DataFrame(rows)
    effect=float(frame.difference.mean())
    return (effect,frame) if details else effect


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    trials=pd.read_csv(source/'recordings/2024-12-10/trials.csv')
    units=pd.read_csv(source/'recordings/2024-12-10/units.csv')
    checkpoint=load_checkpoint(source/'checkpoint_best.pt')
    identity,states=assemble_latents(source,checkpoint,trials,units)
    joint,_=decoder_features(checkpoint,identity,states,cfg)
    joint=joint[:,units.ccf_acronym.eq('CP').to_numpy()]
    if not np.isfinite(joint).all() or not np.all(np.diff(trials.stored_trial_index)>0):
        raise ValueError('Invalid latent/trial alignment.')
    cfg.method=('Only chosen-side trials; independent blocks defined by changes in that spout probability, '
        'not changes in the other spout. At least 5 selected trials per block. Same CP neurons paired throughout. '
        'Euclidean RMS distance between block centroids in concatenated neuron-specific 256D joint representations; '
        'neurons are never pooled before computing distances. Behavioral adjustment: leave-one-probability-block-out '
        'ridge on outcome, log1p(duration), squared log duration, and outcome interactions. '
        'Distant pairs have centers >=10 minutes apart and at least one intervening block. Each same-probability '
        'pair matched to up to 3 different-probability pairs within 5 min in separation and midpoint; matching '
        'also favors similar inverse sample sizes and other-spout probability gaps. Controls may be reused. '
        'One-sided exploratory randomization: permute whole-block probability labels within chronological tertiles; '
        'rerun matching for each permutation, retaining dependence between all pairs sharing a block. '
        'Circular block-label shifts reported as an autocorrelation-preserving sensitivity with few possible shifts. '
        'Neither null guarantees exact exchangeability of nonstationary recording blocks; no independent-pair test. '
        'All inference is within this recording and frozen representation, not across animals.')
    OmegaConf.save(cfg,output/'config.yaml')
    summaries,block_tables,pair_tables,match_tables,null_tables,plot_data=[],[],[],[],[],[]
    rng=np.random.default_rng(int(cfg.seed))
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for side in ['left','right']:
            column='reward_probability'+side[0].upper()
            other='reward_probability'+('R' if side=='left' else 'L')
            all_groups=np.r_[True,np.diff(trials[column])!=0].cumsum()-1
            selected=trials.condition.str.startswith(side).to_numpy()
            local=trials.loc[selected].copy().reset_index(drop=True)
            local['block']=all_groups[selected]
            local['minute']=local.onset_s/60
            blocks=local.groupby('block').agg(probability=(column,'first'),other_probability=(other,'mean'),
                minute=('minute','mean'),first_minute=('minute','min'),last_minute=('minute','max'),
                trials=('condition','size'),reward_fraction=('rewarded','mean'),duration_s=('bout_duration_s','mean')).reset_index()
            blocks=blocks[blocks.trials>=cfg.minimum_trials].reset_index(drop=True)
            raw=joint[selected].reshape(len(local),-1).astype(float)
            adjusted=adjust_behavior(joint[selected],local,local.block.to_numpy(),float(cfg.nuisance_ridge))
            pairs,cost=block_pairs(blocks,cfg)
            labels=np.round(blocks.probability.to_numpy()*10).astype(int)
            strata=np.array_split(np.arange(len(blocks)),int(cfg.temporal_strata))
            permutations=[]
            for _ in range(int(cfg.permutations)):
                perm=labels.copy()
                for indices in strata:perm[indices]=rng.permutation(perm[indices])
                permutations.append(perm)
            block_tables.append(blocks.assign(side=side))
            matrices={}
            for name,values in [('raw',raw),('behavior_adjusted',adjusted)]:
                centroids=np.stack([values[local.block.eq(b)].mean(0) for b in blocks.block])
                distances=squareform(pdist(centroids))/np.sqrt(centroids.shape[1])
                np.testing.assert_allclose(np.diag(distances),0)
                pair_distances=distances[pairs.i.to_numpy(),pairs.j.to_numpy()]
                effect,matches=matched_effect(labels,pair_distances,pairs,cost,int(cfg.matched_controls),True)
                null=np.array([matched_effect(p,pair_distances,pairs,cost,int(cfg.matched_controls)) for p in permutations])
                circular=np.array([matched_effect(np.roll(labels,k),pair_distances,pairs,cost,int(cfg.matched_controls)) for k in range(len(labels))])
                finite=np.isfinite(null)
                p=(1+np.sum(null[finite]>=effect))/(1+finite.sum())
                circular_p=np.mean(circular[np.isfinite(circular)]>=effect)
                scale=matches.different_distance.mean()
                summaries.append(dict(side=side,representation=name,blocks=len(blocks),trials=int(blocks.trials.sum()),
                    distant_pairs=len(pairs),same_pairs=int(np.sum(labels[pairs.i]==labels[pairs.j])),matched_pairs=len(matches),
                    same_distance=matches.same_distance.mean(),different_distance=scale,effect=effect,
                    relative_reduction=effect/scale,permutation_p=p,circular_shift_p=circular_p,
                    permutation_effect_mean=np.nanmean(null),valid_permutations=int(finite.sum())))
                matches['side'],matches['representation']=side,name
                match_tables.append(matches)
                pair_tables.append(pairs.assign(side=side,representation=name,distance=pair_distances,
                    same_probability=labels[pairs.i]==labels[pairs.j]))
                null_tables.append(pd.DataFrame(dict(side=side,representation=name,permutation=np.arange(len(null)),effect=null)))
                pd.DataFrame(distances,index=blocks.block,columns=blocks.block).to_csv(output/f'{side}_{name}_distances.csv')
                matrices[name]=distances
                print(f'{side} {name}: {len(matches)} matched pairs; same probability {effect/scale:+.1%} closer; p={p:.4f}',flush=True)
            plot_data.append(dict(side=side,blocks=blocks,matrices=matrices))
    summary=pd.DataFrame(summaries)
    # Two planned adjusted comparisons: left and right. Bonferroni is conservative under their dependence.
    summary['adjusted_two_side_p']=np.where(summary.representation.eq('behavior_adjusted'),np.minimum(1,2*summary.permutation_p),np.nan)
    summary.to_csv(output/'summary.csv',index=False)
    pd.concat(block_tables,ignore_index=True).to_csv(output/'blocks.csv',index=False)
    pd.concat(pair_tables,ignore_index=True).to_csv(output/'block_pairs.csv',index=False)
    pd.concat(match_tables,ignore_index=True).to_csv(output/'matched_pairs.csv',index=False)
    nulls=pd.concat(null_tables,ignore_index=True)
    nulls.to_csv(output/'permutation_effects.csv',index=False)
    plot_results(summary,plot_data,nulls,output,cfg)
    print(summary.round(5).to_string(index=False),flush=True)
