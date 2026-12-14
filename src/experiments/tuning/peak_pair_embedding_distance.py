"""Relate neuronal timing coupling to distances between trial-pooled NuCLR vectors."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr, false_discovery_control
from omegaconf import OmegaConf
from src.data.io import resolve


def node_permutations(units, repeats, rng, depth_bin_um=None):
    """Permute entire neuron identities, optionally within region and depth bins."""
    n=len(units)
    permutations=np.tile(np.arange(n),(repeats,1))
    if depth_bin_um is None:
        groups=[np.arange(n)]
    else:
        key=units.ccf_acronym.astype(str)+'_'+np.floor(units.depth/depth_bin_um).astype(int).astype(str)
        groups=[np.asarray(indices) for indices in key.groupby(key).groups.values()]
    for group in groups:
        permutations[:,group]=group[np.argsort(rng.random((repeats,len(group))),axis=1)]
    return permutations,groups


def permutation_statistics(distance, pairs, timing, positive, permutations):
    """Evaluate rank association and distance contrast while preserving pair dependence."""
    target=rankdata(timing);target-=target.mean();target/=np.linalg.norm(target)
    association=np.empty(len(permutations));contrast=np.empty(len(permutations))
    for first in range(0,len(permutations),32):
        perm=permutations[first:first+32]
        values=distance[perm[:,pairs[:,0]],perm[:,pairs[:,1]]]
        ranks=rankdata(values,axis=1);ranks-=ranks.mean(1,keepdims=True)
        association[first:first+len(perm)]=(ranks*target).sum(1)/np.linalg.norm(ranks,axis=1)
        contrast[first:first+len(perm)]=values[:,positive].mean(1)-values[:,~positive].mean(1)
    return association,contrast


def run(cfg):
    output=resolve(cfg.output);output.mkdir(parents=True,exist_ok=True)
    source=resolve(cfg.embedding_source);pair_source=resolve(cfg.pair_source)
    units=pd.read_csv(resolve(cfg.units));table=pd.read_csv(pair_source/'pairwise_correlations.csv')
    with np.load(source/'cue_embeddings.npz') as data:
        vectors=data['embedding'].astype(float);active=data['phase_counts'].sum(-1)>0
        ids=data['unit_id'];trial_ids=data['stored_trial_index']
    np.testing.assert_array_equal(ids,units.id)
    if not np.isfinite(vectors).all():raise ValueError('Nonfinite input embeddings')
    support=active.sum(0)
    pooled=np.divide(np.einsum('tud,tu->ud',vectors,active),support[:,None],
        out=np.full(vectors.shape[1:],np.nan),where=support[:,None]>0)
    norms=np.linalg.norm(pooled,axis=1)
    # Averages of individually normalized trials provide a pooling sensitivity check.
    normalized_trials=vectors/np.linalg.norm(vectors,axis=2,keepdims=True)
    pooled_normalized=np.divide(np.einsum('tud,tu->ud',normalized_trials,active),support[:,None],
        out=np.full_like(pooled,np.nan),where=support[:,None]>0)
    summary=[];pair_tables=[];null_arrays={};plots=[];strata_records=[]
    rng=np.random.default_rng(cfg.seed)
    for event in ['onset','offset']:
        part=table[table.event.eq(event)].copy().reset_index(drop=True)
        present=np.unique(part[['unit_a','unit_b']].to_numpy())
        global_rows=pd.Index(ids).get_indexer(present)
        if (global_rows<0).any() or not np.isfinite(pooled[global_rows]).all() or (norms[global_rows]==0).any():
            raise ValueError('A tested neuron lacks an identifiable nonzero pooled embedding')
        metadata=units.iloc[global_rows].reset_index(drop=True)
        pairs=np.column_stack([pd.Index(present).get_indexer(part.unit_a),pd.Index(present).get_indexer(part.unit_b)])
        timing=part.mean_r.to_numpy();positive=(part.q_by.lt(.05)&part.mean_r.gt(0)).to_numpy()
        negative=(part.q_by.lt(.05)&part.mean_r.lt(0)).to_numpy()
        permutation_sets={}
        for control,width in [('unrestricted',None),('region_depth',float(cfg.depth_bin_um))]:
            permutations,groups=node_permutations(metadata,int(cfg.permutations),rng,width)
            permutation_sets[control]=permutations
            if width is not None:
                for group_index,group in enumerate(groups):
                    for u in group:strata_records.append(dict(event=event,stratum=group_index,unit_id=present[u],
                        region=metadata.ccf_acronym.iloc[u],depth_um=metadata.depth.iloc[u],stratum_size=len(group)))
        for metric in ['cosine','euclidean']:
            distance=cdist(pooled[global_rows],pooled[global_rows],metric=metric)
            observed=distance[pairs[:,0],pairs[:,1]]
            rho=spearmanr(timing,observed).statistic
            contrast=observed[positive].mean()-observed[~positive].mean()
            part[f'{metric}_distance']=observed
            part[f'{metric}_percentile']=100*rankdata(observed)/len(observed)
            for control,permutations in permutation_sets.items():
                null_rho,null_contrast=permutation_statistics(distance,pairs,timing,positive,permutations)
                p_rho=(1+sum(null_rho<=rho))/(len(null_rho)+1)
                p_close=(1+sum(null_contrast<=contrast))/(len(null_contrast)+1)
                summary.append(dict(event=event,metric=metric,control=control,neurons=len(present),pairs=len(part),
                    positive_significant_pairs=int(positive.sum()),spearman_rho=rho,p_rank_association=p_rho,
                    significant_mean_distance=observed[positive].mean(),other_mean_distance=observed[~positive].mean(),
                    distance_difference=contrast,percent_closer=100*(1-observed[positive].mean()/observed[~positive].mean()),
                    p_significant_pairs_closer=p_close,null_mean_distance_difference=null_contrast.mean()))
                null_arrays[f'{event}_{metric}_{control}_rho']=null_rho
                null_arrays[f'{event}_{metric}_{control}_contrast']=null_contrast
                print(event,metric,control,f'rho={rho:.4f}, p={p_rho:.4f}; distance contrast={contrast:.4f}, p={p_close:.4f}',flush=True)
            plots.append(dict(event=event,metric=metric,timing=timing,distance=observed,
                positive=positive,negative=negative,rho=rho,contrast=contrast))
        part['depth_difference_um']=abs(metadata.depth.to_numpy()[pairs[:,0]]-metadata.depth.to_numpy()[pairs[:,1]])
        part['same_region']=metadata.ccf_acronym.to_numpy()[pairs[:,0]]==metadata.ccf_acronym.to_numpy()[pairs[:,1]]
        part['cosine_normalized_trial_pool']=cdist(pooled_normalized[global_rows],pooled_normalized[global_rows],metric='cosine')[pairs[:,0],pairs[:,1]]
        pair_tables.append(part)
    summary=pd.DataFrame(summary)
    # Eight directional tests per control: 2 events x 2 metrics x 2 statistics.
    for control in summary.control.unique():
        mask=summary.control.eq(control);p=summary.loc[mask,['p_rank_association','p_significant_pairs_closer']].to_numpy()
        adjusted=false_discovery_control(p.ravel(),method='bh').reshape(p.shape)
        summary.loc[mask,['q_rank_association','q_significant_pairs_closer']]=adjusted
    summary.to_csv(output/'association_summary.csv',index=False)
    joined=pd.concat(pair_tables,ignore_index=True);joined.to_csv(output/'pairs_with_embedding_distances.csv',index=False)
    joined[joined.q_by.lt(.05)].to_csv(output/'significant_pair_distances.csv',index=False)
    pd.DataFrame(strata_records).to_csv(output/'permutation_strata.csv',index=False)
    # Retain expensive static pooling and null computations for exact replotting.
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/embedding_distance_analysis.npz',embedding=pooled,unit_ids=ids,
        active_trials=support,trial_ids=trial_ids,**null_arrays)
    source_config=OmegaConf.load(source/'config.yaml')
    cfg.checkpoint_identity=source_config.checkpoint_identity
    cfg.source_identity=source_config.source_identity
    OmegaConf.save(cfg,output/'config.yaml')
    plot(output,plots,summary,null_arrays)
    (output/'methods.txt').write_text(
        f'Embedding source: {source}/cue_embeddings.npz\n'
        f'Checkpoint: {source_config.checkpoint_identity.encoder_checkpoint}\n'
        'One static vector per neuron: arithmetic mean of the raw 128D pre-projector NuCLR embeddings '
        'over all cached cue trials in which that neuron spiked, window -0.5 to +3 s. '
        'Zero-spike neuron-trials excluded, consistent with previous embedding analyses. '
        f'{len(trial_ids)} cue trials; {sum(support>0)} units with any active trial. '
        'All neurons in the eligible pairwise tests have supported embeddings. '
        'This is a descriptive pooled representation, not a newly learned static code. '
        'The newest encoder training configuration uses recording windows; trial-only describes extraction/pooling here.\n'
        'Cosine distance=1-cosine similarity. Euclidean distance uses raw pooled vectors without final normalization, '
        'so it retains vector magnitude. Euclidean distance of unit-normalized vectors is sqrt(2*cosine distance) '
        'and would give identical rankings; it is not an independent metric. '
        'A sensitivity column uses means of individually unit-normalized trial vectors. No UMAP distances used.\n'
        'Timing association: prior mean within-condition Pearson r, requiring >=3 eligible conditions. '
        'Primary group: prior BY q<0.05, positive timing correlation; the single negative onset pair is kept separately. '
        'Compare mean embedding distance for this group against all other eligible pairs. '
        'Also compute Spearman association between timing r and distance over all eligible pairs.\n'
        f'Nulls: {cfg.permutations} whole-neuron label permutations (seed {cfg.seed}), applying the same '
        'permutation to rows and columns of the embedding distance matrix. Timing graph and pair eligibility remain fixed. '
        'This preserves shared-neuron dependence rather than treating all pairs as independent. '
        f'Restricted permutations keep neurons within their anatomical region and fixed {cfg.depth_bin_um:g}-micrometer '
        'probe-depth bins. This is a local anatomical reference, not a complete covariate adjustment. '
        'Singleton bins remain fixed. One-sided alternatives: negative rank association and smaller distances '
        'for positively correlated pairs. Add-one Monte Carlo p; BH across eight comparisons separately for '
        'each null scheme. Correlation and distance effects are descriptive; reference tests depend on '
        'exchangeability within the chosen strata.\n'
        'The embeddings and timing features derive from overlapping neural recordings. Results are '
        'within-recording associations, not held-out validation or evidence of direct connectivity. '
        'Anatomy, firing rate, trial support, shared behavior and embedding pooling can influence distances.\n'
        'Permutation-method reference: https://scikit.bio/docs/dev/generated/skbio.stats.distance.mantel.html\n')
    print(summary.to_string(index=False),flush=True)


def plot(output,panels,summary,nulls):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,10))
    for ax,panel in zip(axes.ravel(),panels):
        x,y=panel['distance'],panel['timing']
        ax.hexbin(x,y,gridsize=45,mincnt=1,bins='log',cmap='Greys',linewidths=0)
        sig=panel['positive'];ax.scatter(x[sig],y[sig],s=40,facecolors='none',edgecolors='#d55e00',lw=1.4,label='Significant positive pair',zorder=3)
        if panel['negative'].any():ax.scatter(x[panel['negative']],y[panel['negative']],marker='x',color='#0072b2',s=40,label='Significant negative pair')
        ax.set(title=f'{panel["event"].title()} · {panel["metric"].title()} distance',
            xlabel=f'{panel["metric"].title()} distance in 128D',ylabel='Peak-timing correlation (mean r)')
        ax.text(.97,.96,f'Spearman ρ = {panel["rho"]:.3f}',transform=ax.transAxes,ha='right',va='top')
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='lower left',fontsize=8,frameon=False)
    fig.suptitle('December 10 · Timing correlations versus static NuCLR embedding distance',fontsize=17)
    fig.tight_layout(rect=[0,.025,1,.95])
    fig.text(.5,.01,'One mean vector per neuron across active cue trials · orange circles: previously significant positive timing pairs',ha='center',fontsize=10)
    fig.savefig(output/'timing_correlation_vs_embedding_distance.png',dpi=190);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,panel in zip(axes.ravel(),panels):
        event,metric=panel['event'],panel['metric'];null=nulls[f'{event}_{metric}_region_depth_contrast']
        ax.hist(null,bins=40,color='#7b9bb5',edgecolor='white',lw=.2)
        ax.axvline(panel['contrast'],color='#d55e00',lw=2,label='Observed')
        row=summary[summary.event.eq(event)&summary.metric.eq(metric)&summary.control.eq('region_depth')].iloc[0]
        ax.set(title=f'{event.title()} · {metric.title()} distance',
               xlabel='Mean distance: significant pairs − other pairs',ylabel='Permutations')
        ax.text(.97,.94,f'p = {row.p_significant_pairs_closer:.3f}\nBH q = {row.q_significant_pairs_closer:.3f}',
            transform=ax.transAxes,ha='right',va='top')
        ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Are correlated neuron pairs unusually close after matching anatomy?',fontsize=17)
    fig.tight_layout(rect=[0,.04,1,.94]);fig.text(.5,.015,'Shuffle neuron identities within region × 200 µm depth bins · more negative means closer',ha='center',fontsize=10)
    fig.savefig(output/'embedding_proximity_anatomical_control.png',dpi=190);plt.close(fig)
