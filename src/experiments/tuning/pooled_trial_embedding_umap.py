"""Fit one learned-neuron UMAP across all retained trial conditions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import umap


def plot_firing_rate(cfg):
    """Recolor pooled coordinates by the neuron's spike count per two-second context."""
    output = Path(cfg.output) / 'trial_level' / 'pooled'
    frame = pd.read_csv(output / 'pooled_trial_neuron_umap_coordinates.csv')
    rate = frame.cue_window_spike_count.to_numpy() / 2.0
    assert np.isfinite(rate).all() and (rate > 0).all()
    order = np.random.default_rng(cfg.seed).permutation(len(frame))
    norm = LogNorm(vmin=rate.min(), vmax=rate.max())
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(frame.umap_1.iloc[order], frame.umap_2.iloc[order], c=rate[order],
               cmap='viridis', norm=norm, s=3, alpha=.8, linewidths=0)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax,
                 label='Firing rate (spikes/s) · log color scale', fraction=.035, pad=.03)
    ax.set(title=f'All trial types · firing rate\n{len(frame):,} unit–trial points',
           xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.text(.08, .025, 'Same pooled UMAP coordinates. Rate = spikes in −1 to +1 s around the cue divided by 2 s.\n'
             'One point = one unit on one trial; zero-spike windows excluded.', fontsize=10)
    fig.savefig(output / 'pooled_trial_umap_firing_rate.png', dpi=180)
    plt.close(fig)
    print(f'Recolored {len(frame):,} points; firing rate range {rate.min():g}–{rate.max():g} spikes/s.')


def run(cfg):
    source, timing = Path(cfg.source), Path(cfg.timing_source)
    output = Path(cfg.output) / 'trial_level' / 'pooled'
    output.mkdir(exist_ok=True)
    original = pd.read_csv(output.parent / 'trial_neuron_umap_coordinates.csv')
    membership = pd.read_csv(timing / 'cluster_membership.csv')
    frame = original.drop(columns=['umap_1','umap_2']).merge(
        membership[['condition','unit_id','unit_index','cluster']],
        on=['condition','unit_id','unit_index'],how='left',validate='many_to_one')
    assert len(frame)==len(original) and frame.cluster.gt(0).all()
    assert frame.cue_window_spike_count.gt(0).all()
    assert not frame.duplicated(['unit_id','stored_trial_index']).any()
    units, trials = pd.read_csv(source/'units.csv'), pd.read_csv(source/'trials.csv')
    unit_rows = pd.Series(np.arange(len(units)),index=units.id).loc[frame.unit_id].to_numpy()
    trial_rows = pd.Series(np.arange(len(trials)),index=trials.stored_trial_index).loc[frame.stored_trial_index].to_numpy()
    np.testing.assert_allclose(trials.goCue_start_time.to_numpy()[trial_rows],frame.cue_time_s)
    with np.load(source/'cache/trained_full.npz') as data:
        np.testing.assert_array_equal(data['unit_indices'],np.arange(len(units)))
        raw = data['embedding']
    vectors = raw[trial_rows,:,unit_rows].astype(np.float32)
    vectors /= np.linalg.norm(vectors,axis=-1,keepdims=True)
    vectors = vectors.mean(axis=1)
    vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
    assert np.isfinite(vectors).all()
    print(f'Fitting one pooled UMAP: {len(frame):,} points, {frame.unit_id.nunique()} units, {frame.stored_trial_index.nunique()} trials',flush=True)
    coordinates = umap.UMAP(n_neighbors=cfg.neighbors,min_dist=cfg.min_dist,metric='cosine',
                            random_state=cfg.seed,n_jobs=1).fit_transform(vectors)
    assert coordinates.shape==(len(frame),2) and np.isfinite(coordinates).all()
    frame['umap_1'],frame['umap_2'] = coordinates.T
    frame.to_csv(output/'pooled_trial_neuron_umap_coordinates.csv',index=False)
    fig, (left,right) = plt.subplots(1,2,figsize=(15,7))
    part=frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    palette=plt.get_cmap('tab10')
    left.scatter(part.umap_1,part.umap_2,c=palette((part.cluster.to_numpy().astype(int)-1)%10),s=3,alpha=.8,linewidths=0)
    left.legend(handles=[Line2D([],[],marker='o',linestyle='',color=palette((int(k)-1)%10),
                               label=f'C{int(k)} · {len(group):,} points') for k,group in frame.groupby('cluster')],
                frameon=False,fontsize=10)
    upper=float(np.ceil(frame.cue_time_s.max()/60/15)*15)
    norm=Normalize(vmin=0,vmax=upper)
    right.scatter(part.umap_1,part.umap_2,c=part.cue_time_s/60,cmap='viridis',norm=norm,s=3,alpha=.8,linewidths=0)
    for ax,title in [(left,'Existing condition-specific timing cluster'),(right,'Recording time')]:
        ax.set(title=title,xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[],xlim=left.get_xlim(),ylim=left.get_ylim())
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'All trial types · one pooled learned-embedding UMAP\n{len(frame):,} unit–trial points · {frame.unit_id.nunique()} units · {frame.stored_trial_index.nunique()} trials',fontsize=16)
    fig.tight_layout(rect=(0,.13,.91,.88))
    cax=fig.add_axes([.93,.24,.013,.5])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap='viridis'),cax=cax,
                 ticks=np.arange(0,upper+1,15),label='Recording time at trial cue (min)')
    fig.text(.06,.035,'One UMAP fit on original 128D trial-level neuron embeddings, pooling all four trial types; same retained points and zero-spike exclusion.\n'
             'Left colors retain each unit’s trial-type-specific C1/C2 assignment; these are not newly fitted global clusters.\n'
             'A unit can have different cluster colors across trial types. Both panels use identical coordinates and drawing order.',fontsize=10)
    fig.savefig(output/'pooled_trial_umap_cluster_and_time.png',dpi=180)
    plt.close(fig)
    OmegaConf.save(cfg,output/'config.yaml')
    print('Saved pooled UMAP and cluster/time comparison.',flush=True)
