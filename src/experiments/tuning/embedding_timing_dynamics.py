"""Compare neuronal peak-timing coupling with changes in 128D trial embeddings."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr,false_discovery_control
from omegaconf import OmegaConf
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.peak_pair_embedding_distance import node_permutations


def change_metrics(changes,pairs,minimum=20):
    """Aligned displacement cosine and Pearson correlation of displacement sizes."""
    direction=np.full(len(pairs),np.nan);magnitude=direction.copy();support=np.zeros(len(pairs),int)
    for first in range(0,len(pairs),64):
        batch=pairs[first:first+64]
        x,y=changes[batch[:,0]],changes[batch[:,1]]
        good=np.isfinite(x).all(-1)&np.isfinite(y).all(-1)
        x=np.where(good[...,None],x,0);y=np.where(good[...,None],y,0)
        nx,ny=np.linalg.norm(x,axis=-1),np.linalg.norm(y,axis=-1)
        count=good.sum(1);support[first:first+len(batch)]=count
        denominator=np.sqrt((nx**2).sum(1)*(ny**2).sum(1))
        direction[first:first+len(batch)]=np.divide((x*y).sum((1,2)),denominator,
            out=np.full(len(batch),np.nan),where=(count>=minimum)&(denominator>1e-12))
        sx,sy=nx.sum(1),ny.sum(1);safe=np.maximum(count,1)
        vx=np.maximum((nx**2).sum(1)-sx**2/safe,0);vy=np.maximum((ny**2).sum(1)-sy**2/safe,0)
        denominator=np.sqrt(vx*vy)
        magnitude[first:first+len(batch)]=np.divide((nx*ny).sum(1)-sx*sy/safe,denominator,
            out=np.full(len(batch),np.nan),where=(count>=minimum)&(denominator>1e-12))
    return np.clip(direction,-1,1),np.clip(magnitude,-1,1),support


def permutation_scores(matrices,pairs,weights,timing,positive,permutations):
    target=rankdata(timing);target-=target.mean();target/=np.linalg.norm(target)
    association=np.empty(len(permutations));enrichment=association.copy()
    for first in range(0,len(permutations),24):
        perm=permutations[first:first+24]
        values=np.zeros((len(perm),len(pairs)))
        for c,matrix in enumerate(matrices):
            values+=matrix[perm[:,pairs[:,0]],perm[:,pairs[:,1]]]*weights[c]
        values/=weights.sum(0)
        if not np.isfinite(values).all():raise ValueError('Incomplete permutation comparison')
        ranks=rankdata(values,axis=1);ranks-=ranks.mean(1,keepdims=True)
        association[first:first+len(perm)]=(ranks*target).sum(1)/np.linalg.norm(ranks,axis=1)
        enrichment[first:first+len(perm)]=values[:,positive].mean(1)-values[:,~positive].mean(1)
    return association,enrichment


def run(cfg):
    source=resolve(cfg.embedding_source);pair_source=resolve(cfg.pair_source);root=pair_source.parent
    output=resolve(cfg.output);output.mkdir(parents=True,exist_ok=True)
    units=pd.read_csv(resolve(cfg.units));trials=pd.read_csv(root/'trials.csv')
    prior=pd.read_csv(pair_source/'pairwise_correlations.csv')
    conditions=['left_reward','right_reward','left_omission','right_omission']
    with np.load(source/'cue_embeddings.npz') as data:
        vectors=data['embedding'].astype(float);active=data['phase_counts'].sum(-1)>0
        ids,stored_ids=data['unit_id'],data['stored_trial_index']
    np.testing.assert_array_equal(ids,units.id)
    with Recording(cfg.recording) as recording:audited,_=audit_trials(recording)
    matched=audited.loc[trials.trial_index]
    expected=np.char.add(np.where(matched.animal_response.eq(0),'left','right'),np.where(matched.rewarded,'_reward','_omission'))
    np.testing.assert_array_equal(expected,trials.condition)
    indices=pd.Index(stored_ids).get_indexer(matched.stored_trial_index)
    if (indices<0).any() or pd.Series(indices).duplicated().any():raise ValueError('Trial cache mapping is incomplete or duplicated')
    z,active=vectors[indices],active[indices]
    local=[];validity=[];coverage=[];local_support=[]
    for condition in conditions:
        selection=np.flatnonzero(trials.condition.eq(condition));x=z[selection];mask=active[selection]
        count=np.stack([mask[j-2:j+3].sum(0) for j in range(2,len(selection)-2)])
        means=np.stack([np.einsum('tud,tu->ud',x[j-2:j+3],mask[j-2:j+3]) for j in range(2,len(selection)-2)])
        means=np.divide(means,count[...,None],out=np.full_like(means,np.nan),where=count[...,None]>=cfg.minimum_active_trials)
        delta=np.diff(means,axis=0).transpose(1,0,2)
        good=np.isfinite(delta).all(-1);coverage.append(good.mean(1));local.append(delta);validity.append(good);local_support.append(count)
    coverage=np.asarray(coverage)
    in_prior=np.isin(ids,np.unique(prior[['unit_a','unit_b']].to_numpy()))
    eligible=(coverage>=cfg.minimum_change_coverage).all(0)&in_prior
    retained=np.flatnonzero(eligible);metadata=units.iloc[retained].reset_index(drop=True);retained_ids=ids[retained]
    coverage_frame=units[['id','ccf_acronym','label']].copy()
    for c,condition in enumerate(conditions):coverage_frame[condition+'_change_coverage']=coverage[c]
    coverage_frame['retained']=eligible;coverage_frame.to_csv(output/'embedding_support.csv',index=False)
    pairs=np.column_stack(np.triu_indices(len(retained),1))
    matrices=np.full((3,4,len(retained),len(retained)),np.nan)
    supports=np.zeros((4,len(retained),len(retained)),int)
    for c,condition in enumerate(conditions):
        delta=local[c][retained]
        direction,magnitude,support=change_metrics(delta,pairs,cfg.minimum_shared_changes)
        population_mean=np.nanmean(delta,axis=0)
        residual=delta-population_mean[None]
        centered,_,_=change_metrics(residual,pairs,cfg.minimum_shared_changes)
        for metric,values in enumerate([direction,magnitude,centered]):
            matrices[metric,c,pairs[:,0],pairs[:,1]]=values
            matrices[metric,c,pairs[:,1],pairs[:,0]]=values
            np.fill_diagonal(matrices[metric,c],1)
        supports[c,pairs[:,0],pairs[:,1]]=support;supports[c,pairs[:,1],pairs[:,0]]=support
        if not np.isfinite(matrices[:,c]).all():raise ValueError('Support filter leaves undefined pairwise change metrics')
        print(f'{condition}: {len(retained)} neurons; minimum joint change support {support.min()}',flush=True)
    metrics=['direction','magnitude'];rng=np.random.default_rng(cfg.seed)
    summary=[];tables=[];panels=[];nulls={}
    for event in ['onset','offset']:
        part=prior[prior.event.eq(event)].copy()
        keep=part.unit_a.isin(retained_ids)&part.unit_b.isin(retained_ids)
        omitted=part.loc[~keep&part.q_by.lt(.05)].copy();omitted.to_csv(output/f'{event}_excluded_significant_pairs.csv',index=False)
        part=part.loc[keep].reset_index(drop=True)
        event_ids=np.unique(part[['unit_a','unit_b']].to_numpy())
        event_rows=pd.Index(retained_ids).get_indexer(event_ids)
        local_metadata=metadata.iloc[event_rows].reset_index(drop=True)
        pair_index=np.column_stack([pd.Index(event_ids).get_indexer(part.unit_a),pd.Index(event_ids).get_indexer(part.unit_b)])
        weights=np.stack([np.isfinite(part['r_'+condition]).to_numpy() for condition in conditions])
        timing=part.mean_r.to_numpy();positive=(part.q_by.lt(.05)&part.mean_r.gt(0)).to_numpy()
        negative=(part.q_by.lt(.05)&part.mean_r.lt(0)).to_numpy()
        event_matrices=matrices[:,:,event_rows][:,:,:,event_rows]
        assert np.all(weights.sum(0)>=3)
        permutations={}
        for control,width in [('unrestricted',None),('region_depth',float(cfg.depth_bin_um))]:
            permutations[control],_=node_permutations(local_metadata,int(cfg.permutations),rng,width)
        for metric,name in enumerate(metrics):
            values=sum(event_matrices[metric,c,pair_index[:,0],pair_index[:,1]]*weights[c] for c in range(4))/weights.sum(0)
            rho=spearmanr(timing,values).statistic;effect=values[positive].mean()-values[~positive].mean()
            part['embedding_change_'+name]=values
            for control,perm in permutations.items():
                nr,ne=permutation_scores(event_matrices[metric],pair_index,weights,timing,positive,perm)
                p_rho=(1+sum(nr>=rho))/(len(nr)+1);p_effect=(1+sum(ne>=effect))/(len(ne)+1)
                summary.append(dict(event=event,metric=name,control=control,neurons=len(event_ids),pairs=len(part),
                    significant_positive_pairs=int(positive.sum()),rho=rho,p_association=p_rho,
                    mean_significant=values[positive].mean(),mean_other=values[~positive].mean(),difference=effect,
                    p_enrichment=p_effect,reference_mean_difference=ne.mean()))
                nulls[f'{event}_{name}_{control}_rho']=nr;nulls[f'{event}_{name}_{control}_difference']=ne
                print(event,name,control,f'rho={rho:.3f}, p={p_rho:.4f}; excess={effect:.3f}, p={p_effect:.4f}',flush=True)
            panels.append(dict(event=event,metric=name,timing=timing,values=values,positive=positive,negative=negative,rho=rho))
        part['population_residual_direction']=sum(event_matrices[2,c,pair_index[:,0],pair_index[:,1]]*weights[c] for c in range(4))/weights.sum(0)
        for c,condition in enumerate(conditions):
            part['direction_'+condition]=event_matrices[0,c,pair_index[:,0],pair_index[:,1]]
            part['magnitude_'+condition]=event_matrices[1,c,pair_index[:,0],pair_index[:,1]]
        tables.append(part)
    summary=pd.DataFrame(summary)
    for control in summary.control.unique():
        mask=summary.control.eq(control);p=summary.loc[mask,['p_association','p_enrichment']].to_numpy()
        summary.loc[mask,['q_association','q_enrichment']]=false_discovery_control(p.ravel(),method='bh').reshape(p.shape)
    summary.to_csv(output/'association_summary.csv',index=False)
    combined=pd.concat(tables,ignore_index=True);combined.to_csv(output/'pairwise_embedding_changes.csv',index=False)
    combined[combined.q_by.lt(.05)].to_csv(output/'significant_pair_embedding_changes.csv',index=False)
    sensitivity=[]
    static=pd.read_csv(pair_source/'nuclr_embedding_distances/pairs_with_embedding_distances.csv')
    for event,part in combined.groupby('event',sort=False):
        matched=part.merge(static[['event','unit_a','unit_b','cosine_distance','euclidean_distance']],on=['event','unit_a','unit_b'],validate='one_to_one')
        sig=matched.q_by.lt(.05)&matched.mean_r.gt(0)
        for variable in ['cosine_distance','euclidean_distance','population_residual_direction']:
            sensitivity.append(dict(event=event,metric=variable,rho=spearmanr(matched.mean_r,matched[variable]).statistic,
                mean_significant=matched.loc[sig,variable].mean(),mean_other=matched.loc[~sig,variable].mean()))
    pd.DataFrame(sensitivity).to_csv(output/'sensitivity_summary.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/dynamic_embedding_metrics.npz',unit_ids=retained_ids,conditions=conditions,
        metrics=matrices,shared_changes=supports,**nulls)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(output,panels,summary)
    (output/'methods.txt').write_text(
        f'Embedding source: {source}/cue_embeddings.npz\n'
        'Newest NuCLR encoder, 128D pre-projector vectors from cue windows -0.5 to +3 s. '
        'Map peak-timing trial_index through audited stored_trial_index to embedding cache IDs; '
        'assert unit identities, choice/outcome, unique complete trial mapping. '
        'No whole-recording pooling. For each condition and neuron, take the active-trial mean '
        'within each centered five-trial window; keep only full windows and require >=3 active trials. '
        'Subtract successive window vectors to form 128D displacement vectors. '
        'Adjacent windows share four trials, and same-condition trials can be separated by intervening trials. '
        'Changes are per trial-window step, not velocity per second. No additional temporal smoothing.\n'
        f'Primary cohort: >= {cfg.minimum_change_coverage:.0%} defined displacement vectors in each of four conditions '
        f'and >= {cfg.minimum_shared_changes} shared changes for every comparison. '
        'Only prior eligible peak-timing pairs with both neurons retained are analyzed. '
        'Excluded prior significant pairs are saved explicitly.\n'
        'Direction similarity = sum_t dot(delta_i,delta_j) / sqrt(sum_t ||delta_i||^2 sum_t ||delta_j||^2), '
        'using jointly defined changes. It is a magnitude-weighted displacement cosine; '
        'positive means aligned motion, negative opposing motion. Static offsets between neurons cancel. '
        'Magnitude similarity = Pearson correlation across jointly defined ||delta|| values; '
        'positive means large/small changes occur on the same steps, regardless of direction. '
        'Average condition metrics equally over exactly the conditions eligible for each prior timing pair.\n'
        'Association: Spearman correlation of prior timing r with embedding-change similarity; '
        'enrichment: mean similarity for prior positive BY-significant timing pairs minus other eligible pairs. '
        f'{cfg.permutations} whole-neuron identity permutations, same permutation across conditions. '
        f'Unrestricted reference and region x {cfg.depth_bin_um:g}-micrometer probe-depth strata reference. '
        'Preserve trajectory autocorrelation and dependence between pairs sharing a neuron; '
        'do not shuffle individual trials or treat pairs as independent. Original timing eligibility weights remain fixed. '
        'Add-one, upper-tail Monte Carlo p; BH across eight tests per reference scheme. '
        'Exchangeability within strata is an exploratory assumption.\n'
        'Sensitivity: subtract each condition/window population-average displacement before recomputing direction similarity; '
        'this removes common population motion but can also remove genuine common behavioral signals. '
        'Compare static distances on the same retained pairs, to avoid attributing a cohort change to a representation change. '
        'Sensitivities are descriptive and not new significance tests.\n'
        'Embeddings and peak latencies come from overlapping spikes in the same recording. '
        'Shared encoder context, activity rate, behavior, active-trial selection and recording drift can contribute. '
        'Associations do not establish independent decoding, direct connectivity or causal interactions.\n')
    print(summary.to_string(index=False),flush=True)
    print(pd.DataFrame(sensitivity).to_string(index=False),flush=True)


def plot(output,panels,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,10))
    for ax,panel in zip(axes.ravel(),panels):
        x,y=panel['timing'],panel['values']
        ax.hexbin(x,y,gridsize=40,mincnt=1,bins='log',cmap='Greys',linewidths=0)
        sig=panel['positive'];ax.scatter(x[sig],y[sig],s=42,facecolors='none',edgecolors='#d55e00',lw=1.4,label='Previously significant timing pair')
        if panel['negative'].any():ax.scatter(x[panel['negative']],y[panel['negative']],marker='x',color='#0072b2',s=35)
        ax.set(title=f'{panel["event"].title()} · Change {panel["metric"]}',xlabel='Peak-timing correlation (mean r)',
            ylabel='Embedding displacement alignment' if panel['metric']=='direction' else 'Correlation of embedding-change sizes')
        row=summary[summary.event.eq(panel['event'])&summary.metric.eq(panel['metric'])&summary.control.eq('region_depth')].iloc[0]
        ax.text(.03,.97,f'Spearman ρ = {panel["rho"]:.3f}\nAnatomy-restricted q = {row.q_association:.3g}',transform=ax.transAxes,va='top',fontsize=10)
        ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower right',fontsize=8,frameon=False)
    fig.suptitle('December 10 · Do neurons with coupled timing have coupled embedding changes?',fontsize=17)
    fig.tight_layout(rect=[0,.03,1,.94]);fig.text(.5,.012,'128D embedding differences between adjacent five-trial windows · choice/outcome analyzed separately',ha='center',fontsize=10)
    fig.savefig(output/'timing_vs_embedding_changes.png',dpi=190);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric in zip(axes,['direction','magnitude']):
        part=summary[summary.metric.eq(metric)&summary.control.eq('region_depth')]
        x=np.arange(2);ax.bar(x-.18,part.mean_other,width=.36,color='#aaa',label='Other eligible pairs')
        ax.bar(x+.18,part.mean_significant,width=.36,color='#d55e00',label='Significant positive timing pairs')
        for j,row in enumerate(part.itertuples()):ax.text(j,max(row.mean_other,row.mean_significant)+.02,f'q = {row.q_enrichment:.3g}',ha='center')
        ax.set(xticks=x,xticklabels=part.event.str.title(),title=f'Embedding change {metric}',ylabel='Mean embedding-change similarity')
        ax.spines[['top','right']].set_visible(False);ax.margins(y=.25)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle('Do the previously significant timing pairs show stronger embedding coupling?',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(output/'significant_pairs_embedding_change_similarity.png',dpi=190);plt.close(fig)
