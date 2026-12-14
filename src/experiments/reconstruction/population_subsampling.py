"""Fixed-checkpoint population perturbations of the shared trial encoder."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from src.common.checkpoints import checkpoint_signature
from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.experiments.reconstruction.pooled_data import load_cached, response_masks
from src.experiments.reconstruction.pooled_evaluate import get_batch


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


@torch.inference_mode()
def encode(model, record, identities, neurons, train_cfg, cfg):
    neurons = torch.as_tensor(neurons, dtype=torch.long)
    codes = identities[neurons.to(cfg.device)]
    result = []
    for start in range(0, len(record['trials']), cfg.batch_size):
        rows = slice(start, start+cfg.batch_size)
        # FP32 with dropout disabled isolates population effects from stochasticity.
        hidden = record['diagnostic_mask'][rows][:, neurons].to(cfg.device)
        tokens, _ = model.encode(*get_batch(record, rows, cfg.device, neurons), hidden, train_cfg.data.bin_size_s)
        states = model.trial_codes(tokens, codes)
        result.append(states.cpu().numpy())
    return np.concatenate(result)


def compare(reference, values):
    reference_center = reference-reference.mean(0)
    delta = values-reference
    center_shift = delta.mean(0)
    # Exact RMS distance between distinct trial pairs in the full-population space.
    scale_squared = 2*len(reference)/(len(reference)-1)*np.mean(np.sum(reference_center**2, axis=1))
    norm_reference, norm_values = normalized(reference), normalized(values)
    similarity = norm_values@norm_reference.T
    matches = similarity.argmax(1) == np.arange(len(reference))
    centered_matches = (normalized(values-values.mean(0))@normalized(reference_center).T).argmax(1) == np.arange(len(reference))
    result = dict(
        cosine_distance=float(np.mean(np.maximum(0, 1-np.sum(norm_reference*norm_values,axis=1)))),
        normalized_rms_shift=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))/scale_squared)),
        normalized_centroid_shift=float(np.sqrt(np.sum(center_shift**2)/scale_squared)),
        normalized_centered_shift=float(np.sqrt(np.mean(np.sum((delta-center_shift)**2,axis=1))/scale_squared)),
        same_trial_retrieval=float(matches.mean()), centered_same_trial_retrieval=float(centered_matches.mean()),
        max_absolute_difference=float(np.max(np.abs(delta))))
    np.testing.assert_allclose(result['normalized_rms_shift']**2,
        result['normalized_centroid_shift']**2+result['normalized_centered_shift']**2, rtol=2e-5, atol=1e-10)
    return result


def session_agreement(values, labels, neighbors):
    candidates = NearestNeighbors(n_neighbors=neighbors+1, metric='cosine').fit(values).kneighbors(values, return_distance=False)
    nearest = np.stack([row[row != i][:neighbors] for i,row in enumerate(candidates)])
    return float((labels[nearest] == labels[:,None]).mean())


def plot_results(table, matched, trajectories, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fractions = table[table.kind.eq('fraction')]
    means = fractions.groupby(['session','requested_fraction'],as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(2,2,figsize=(13,9))
    panels = [('normalized_rms_shift','Latent displacement relative to trial variation','RMS shift / typical inter-trial distance',1.),
              ('same_trial_retrieval','Retrieve the same trial from full-population latents','Same-trial retrieval within session (%)',100.),
              ('normalized_centroid_shift','Systematic session-centroid shift','Centroid shift / typical inter-trial distance',1.)]
    colors = dict(zip(means.session.unique(),plt.get_cmap('tab20').colors))
    for ax,(field,title,ylabel,multiplier) in zip(axes.flat[:3],panels):
        for session,group in means.groupby('session',sort=False):
            ax.plot(100*group.requested_fraction,multiplier*group[field],color=colors[session],alpha=.5,lw=1,label=session)
        median = means.groupby('requested_fraction')[field].median()
        ax.plot(100*median.index,multiplier*median.values,'o-',color='#203447',lw=2.5,label='Median across sessions')
        ax.set(title=title,xlabel='Requested neurons retained (%)',ylabel=ylabel,xticks=[10,25,50,75,100])
    axes[0,0].axhline(1,color='#777777',ls=':',lw=1)
    axes[0,1].set_ylim(0,103)
    ax = axes[1,1]
    sizes = sorted(matched.neurons_per_session.unique())
    for i,size in enumerate(sizes):
        group=matched[matched.neurons_per_session.eq(size)]
        baseline=group.full_population_agreement.iloc[0]*100
        ax.scatter(np.full(len(group),i)+np.linspace(-.08,.08,len(group)),100*group.subset_agreement,color='#327c9f',s=28)
        ax.plot([i-.23,i+.23],[baseline]*2,color='#b06a39',lw=2,label='Matched full-population baseline' if i==0 else None)
        ax.scatter(i,100*group.subset_agreement.mean(),marker='_',s=500,color='#173447',zorder=4)
    ax.set(xticks=range(len(sizes)),xticklabels=[f'{size} neurons\n{int(matched[matched.neurons_per_session.eq(size)].sessions.iloc[0])} sessions' for size in sizes],
           title='Same-session neighbors after equalizing population size',ylabel='Same-session agreement (%)')
    ax.axhline(100*matched.random_expectation.iloc[0],color='#777777',ls=':',label='Random-neighbor expectation')
    ax.set_ylim(0,100)
    ax.legend(frameon=False,fontsize=8)
    axes[0,0].legend(handles=axes[0,0].get_legend_handles_labels()[0][-1:],labels=['Median across sessions'],frameon=False,fontsize=9)
    for ax in axes.flat: ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.15)
    fig.suptitle('Trial-latent sensitivity to neuron subsampling · fixed checkpoint',fontsize=17,weight='bold')
    fig.text(.04,.015,'Thin lines: session means over 10 fixed neuron subsets. Fractions are rounded to whole neurons (minimum one). Retrieval uses same-session full-population trials.\nAll activity, masks, neuron embeddings and weights held fixed; encoder evaluated in FP32. Equal-size comparisons use the same eligible sessions/trials as their baseline.',fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.94)); fig.savefig(output/'population_subsampling_summary.png',dpi=180); plt.close(fig)

    if not trajectories:
        return
    fig, axes = plt.subplots(3,4,figsize=(17,12))
    for ax,(session,reference,subset) in zip(axes.flat,trajectories):
        pca=PCA(n_components=2,svd_solver='full').fit(reference)
        full=pca.transform(reference); smaller=pca.transform(subset)
        rows=np.sort(np.random.default_rng(17).choice(len(full),min(80,len(full)),replace=False))
        for i in rows: ax.plot([full[i,0],smaller[i,0]],[full[i,1],smaller[i,1]],color='#9ba7b0',alpha=.45,lw=.6)
        ax.scatter(*full[rows].T,s=12,color='#237ca6',label='Full population')
        ax.scatter(*smaller[rows].T,s=12,color='#d58939',label='Half population')
        ax.set(title=session,xlabel='Full-population PC1',ylabel='Full-population PC2')
        ax.spines[['top','right']].set_visible(False)
    axes.flat[-1].axis('off'); axes.flat[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Same trials before and after retaining half the neurons',fontsize=17,weight='bold')
    fig.text(.04,.015,'One fixed random subset per session; 80 example trials shown. Lines connect the same trial. Both sets use the same full-population PCA transform.\nNo alignment, recentering of subsets, or UMAP refitting. All quantitative metrics use every eligible trial and all 10 subset draws in the original 64D space.',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.94)); fig.savefig(output/'half_population_trial_displacement.png',dpi=180); plt.close(fig)


def run(cfg):
    source,output=Path(cfg.source),Path(cfg.output)
    if cfg.repeats < 2 or any(f <= 0 or f > 1 for f in cfg.fractions):
        raise ValueError('Use at least two repeats and fractions in (0,1]')
    output.mkdir(parents=True,exist_ok=False)
    signature=checkpoint_signature(source/'checkpoint.pt')
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    saved=torch.load(source/'checkpoint.pt',map_location='cpu',weights_only=False)
    train_cfg=OmegaConf.create(saved['config'])
    if saved['smoke'] or saved['epoch'] != train_cfg.epochs: raise ValueError('Use a completed training run')
    cfg.checkpoint_sha256=signature
    OmegaConf.save(cfg,output/'config.yaml')
    model=FrozenIdentityReconstruction(train_cfg.backbone,**OmegaConf.to_container(train_cfg.model)).to(cfg.device).eval()
    model.load_state_dict(saved['model'])
    records=load_cached(train_cfg,source)
    rows, controls, selections, trajectories = [], [], [], []
    full_states, matched_states = {}, {int(size):{} for size in cfg.matched_sizes}
    for index,(session,record) in enumerate(records.items()):
        n=len(record['units']); rng=np.random.default_rng(cfg.seed+index)
        record['diagnostic_mask']=response_masks(record['targets'].shape,train_cfg.masking.fraction,
            train_cfg.masking.block_bins,train_cfg.seed+10000+index)
        with np.load(source/'epochs'/f'epoch_{saved["epoch"]:02d}'/f'{session}_embeddings.npz') as z:
            identities=torch.from_numpy(z['static_embeddings'].copy()).to(cfg.device)
            previous=z['trial_latents'].copy()
        full=encode(model,record,identities,np.arange(n),train_cfg,cfg)
        full_states[session]=full
        controls.append(dict(session=session,control='saved_bfloat16_vs_fresh_float32',**compare(full,previous)))
        for name,neurons in [('repeat',np.arange(n)),('permutation',rng.permutation(n)),('duplicate_all_twice',np.tile(np.arange(n),2))]:
            stats=compare(full,encode(model,record,identities,neurons,train_cfg,cfg))
            controls.append(dict(session=session,control=name,**stats))
            if stats['normalized_rms_shift'] > 1e-4 or stats['same_trial_retrieval'] < 1:
                raise RuntimeError(f'Invariance control failed: {session} {name}: {stats}')
        cases=[('fraction',float(f),max(1,round(n*f))) for f in cfg.fractions]
        cases += [('matched',np.nan,int(size)) for size in cfg.matched_sizes if size <= n]
        repeated = {size:[] for size in sorted({k for _,_,k in cases if k < n})}
        for repeat in range(cfg.repeats):
            permutation=rng.permutation(n)
            values_by_size={n:full}
            for size in repeated:
                chosen=np.sort(permutation[:size])
                states=encode(model,record,identities,chosen,train_cfg,cfg)
                if not np.isfinite(states).all(): raise FloatingPointError('Nonfinite subset latents')
                values_by_size[size]=states; repeated[size].append(states)
                for unit in chosen:
                    selections.append(dict(session=session,repeat=repeat,retained_neurons=size,unit_id=record['units'].id.iloc[unit]))
            for kind,fraction,size in cases:
                if size==n and repeat > 0: continue
                rows.append(dict(session=session,trials=len(full),full_neurons=n,kind=kind,
                    requested_fraction=fraction,actual_fraction=size/n,retained_neurons=size,repeat=repeat,
                    **compare(full,values_by_size[size])))
            if repeat==0:
                half=max(1,round(n*.5))
                trajectories.append((session,full,values_by_size[half]))
        for size in cfg.matched_sizes:
            if size <= n:
                matched_states[int(size)][session]=np.stack(repeated[int(size)]) if size < n else np.repeat(full[None],cfg.repeats,axis=0)
        pd.DataFrame(rows).to_csv(output/'subset_metrics.csv',index=False)
        pd.DataFrame(controls).to_csv(output/'invariance_controls.csv',index=False)
        print(f'{session}: {n} neurons, {len(full)} trials; completed {cfg.repeats} draws at {sorted(repeated)} neurons',flush=True)
    pd.DataFrame(selections).to_csv(output/'sampled_units.csv',index=False)
    matched_rows=[]
    for size,session_values in matched_states.items():
        sessions=list(session_values)
        if len(sessions) < 2: continue
        reference=np.concatenate([full_states[key] for key in sessions])
        labels=np.concatenate([np.repeat(key,len(full_states[key])) for key in sessions])
        baseline=session_agreement(reference,labels,cfg.neighbors)
        counts=pd.Series(labels).value_counts()
        chance=float(((pd.Series(labels).map(counts)-1)/(len(labels)-1)).mean())
        for repeat in range(cfg.repeats):
            values=np.concatenate([session_values[key][repeat] for key in sessions])
            agreement=session_agreement(values,labels,cfg.neighbors)
            matched_rows.append(dict(neurons_per_session=size,repeat=repeat,sessions=len(sessions),trials=len(labels),
                full_population_agreement=baseline,subset_agreement=agreement,random_expectation=chance))
        print(f'Matched {size}-neuron analysis: {len(sessions)} sessions; full={baseline:.3%}, subset={np.mean([r["subset_agreement"] for r in matched_rows if r["neurons_per_session"]==size]):.3%}',flush=True)
    table=pd.DataFrame(rows); matched=pd.DataFrame(matched_rows)
    matched.to_csv(output/'matched_population_session_neighbors.csv',index=False)
    summary=table[table.kind.eq('fraction')].groupby(['session','requested_fraction'],as_index=False).mean(numeric_only=True)
    summary.to_csv(output/'session_subset_summary.csv',index=False)
    plot_results(table,matched,trajectories,output)
    if checkpoint_signature(source/'checkpoint.pt') != signature: raise RuntimeError('Source checkpoint changed')
    print(summary.groupby('requested_fraction')[['normalized_rms_shift','normalized_centroid_shift','normalized_centered_shift','same_trial_retrieval']].median().round(4).to_string(),flush=True)
    print(f'Completed: {output}',flush=True)
