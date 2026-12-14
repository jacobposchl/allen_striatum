"""Transfer fixed December 10 embedding clusters to anatomical coordinates."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import selected_units
from src.models.population_forecast import PopulationForecastNuCLR
from src.experiments.forecasting.cue_trial import cue_counts
from src.experiments.forecasting.neuron_geometry_data import extract
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def normalized_phases(raw):
    vectors=raw.astype(np.float32)
    vectors/=np.linalg.norm(vectors,axis=-1,keepdims=True)
    vectors=vectors.mean(1)
    return vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)


def recording_embeddings(cfg, pooled, checkpoint, training, recording_id, trials, model):
    output=Path(cfg.output)/'cache'/recording_id
    output.mkdir(parents=True,exist_ok=True)
    expected=checkpoint['recordings'][recording_id]
    with Recording(Path(training.recording_root)/f'{recording_id}.h5') as rec:
        _,units=selected_units(rec,training.regions,training.sorting)
        assert units.source_unit_row.to_list()==list(expected['source_unit_rows'])
        assert rec.identity==expected['source_identity']==pooled.sources[recording_id].source_identity
        counts=cue_counts(rec,units,trials.goCue_start_time.to_numpy(),50,.02)
        cue_spikes=counts.sum(-1)
        identity=rec.identity
    cache=output/'embeddings.npz'
    signature=dict(checkpoint_sha256=pooled.checkpoint_sha256,source_identity=identity,
                   trial_ids=trials.stored_trial_index.astype(int).to_list(),
                   source_unit_rows=units.source_unit_row.astype(int).to_list())
    if cache.exists():
        assert OmegaConf.to_container(OmegaConf.load(output/'extraction.yaml'))==signature
        with np.load(cache) as data:
            vectors=data['embedding'];dynamic=data['dynamic']
            np.testing.assert_array_equal(data['unit_id'],units.id)
            np.testing.assert_array_equal(data['stored_trial_index'],trials.stored_trial_index)
            np.testing.assert_array_equal(data['cue_spikes'],cue_spikes)
    else:
        if recording_id.startswith('745502_2024-12-10'):
            source=Path(cfg.dec10_extraction)
            old_trials=pd.read_csv(source/'trials.csv')
            old_units=pd.read_csv(source/'units.csv')
            np.testing.assert_array_equal(old_trials.stored_trial_index,trials.stored_trial_index)
            np.testing.assert_array_equal(old_units.id,units.id)
            assert OmegaConf.load(source/'cache/extraction.yaml').checkpoint_sha256==pooled.checkpoint_sha256
            with np.load(source/'cache/trained_full.npz') as data:
                vectors=normalized_phases(data['embedding']);dynamic=data['dynamic'].reshape(len(trials),-1)
        elif recording_id.startswith('754313_2025-04-09'):
            source=Path(cfg.apr09_extraction)
            assert OmegaConf.load(source/'cache/extraction.yaml').checkpoint_sha256==pooled.checkpoint_sha256
            with np.load(source/'cache/trial_embeddings.npz') as data:
                np.testing.assert_array_equal(data['unit_id'],units.id)
                np.testing.assert_array_equal(data['stored_trial_index'],trials.stored_trial_index)
                vectors=data['embedding'];dynamic=data['dynamic'].reshape(len(trials),-1)
        else:
            windows=counts.reshape(len(trials),len(units),2,50).transpose(0,2,1,3).reshape(-1,len(units),50)
            print(f'Extracting {recording_id}: {len(trials)} trials × {len(units)} neurons',flush=True)
            dynamic,raw=extract(model,windows,np.arange(len(units)),cfg)
            vectors=normalized_phases(raw.reshape(len(trials),2,len(units),128))
            dynamic=dynamic.reshape(len(trials),64)
        np.savez_compressed(cache,embedding=vectors,dynamic=dynamic,cue_spikes=cue_spikes,
                            unit_id=units.id.to_numpy(),stored_trial_index=trials.stored_trial_index.to_numpy())
        OmegaConf.save(OmegaConf.create(signature),output/'extraction.yaml')
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors,axis=-1),1,atol=2e-6)
    return units,vectors,cue_spikes,dynamic


def classify(trials,units,vectors,counts,centers,recording_id,cfg):
    point_tables=[];summaries=[]
    units=units.copy().reset_index(drop=True)
    units['ap_mm']=units.ccf_ap/1000
    units['dv_mm']=units.ccf_dv/1000
    units['ml_mm']=units.ccf_ml/1000
    units['display_ap_mm']=units.ap_mm
    # Only co-located units are spread; exact CCF coordinates remain in the table.
    for _,group in units.groupby(['ccf_ap','ccf_dv'],sort=False):
        if len(group)>1:
            units.loc[group.index,'display_ap_mm']+=np.linspace(-cfg.duplicate_site_ap_jitter_mm,cfg.duplicate_site_ap_jitter_mm,len(group))
    for condition in CONDITIONS:
        trial_ids=np.flatnonzero(trials.condition.eq(condition))
        ti,ui=np.where(counts[trial_ids]>0)
        ti=trial_ids[ti]
        x=vectors[ti,ui].astype(float)
        # Match sklearn KMeans assignment: Euclidean distance to unnormalized centers.
        distance=np.sum(x*x,axis=1)[:,None]-2*x@centers[condition].T+np.sum(centers[condition]**2,axis=1)
        cluster=np.argmin(distance,axis=1)+1
        point_tables.append(pd.DataFrame(dict(recording_id=recording_id,condition=condition,
                            unit_id=units.id.to_numpy()[ui],stored_trial_index=trials.stored_trial_index.to_numpy()[ti],
                            cue_time_s=trials.goCue_start_time.to_numpy()[ti],embedding_cluster=cluster,
                            cue_spikes=counts[ti,ui],centroid_distance=np.sqrt(np.maximum(distance.min(1),0)))))
        for u,unit in enumerate(units.itertuples()):
            labels=cluster[ui==u]
            votes=np.bincount(labels,minlength=3)[1:]
            total=len(labels)
            dominant=0 if not total or votes[0]==votes[1] else int(np.argmax(votes)+1)
            summaries.append(dict(recording_id=recording_id,animal=str(trials.animal.iloc[0]),
                                  session=str(trials.session.iloc[0])[:10],condition=condition,
                                  unit_id=int(unit.id),global_unit_id=unit.global_unit_id,region=unit.ccf_acronym,
                                  cell_label=unit.label,sorting=unit.decoder_label,
                                  ap_mm=unit.ap_mm,dv_mm=unit.dv_mm,ml_mm=unit.ml_mm,
                                  display_ap_mm=unit.display_ap_mm,active_trials=total,
                                  e1_trials=int(votes[0]),e2_trials=int(votes[1]),dominant_cluster=dominant,
                                  e2_fraction=votes[1]/total if total else np.nan,
                                  dominant_fraction=votes.max()/total if total else np.nan,
                                  membership_status='no_active_trials' if not total else ('tie' if dominant==0 else 'assigned')))
    return pd.concat(point_tables,ignore_index=True),pd.DataFrame(summaries)


def plot_anatomy(cfg,summary,fraction=False):
    output=Path(cfg.output)
    fig,axes=plt.subplots(2,2,figsize=(13,12),sharex=True,sharey=True)
    recordings=summary[['recording_id','session','animal']].drop_duplicates().sort_values('session')
    markers=['o','^','s','D'];palette={0:'#aaaaaa',1:'#1f77b4',2:'#ff7f0e'}
    fraction_cmap=plt.get_cmap('coolwarm').copy();fraction_cmap.set_bad('#aaaaaa')
    rng=np.random.default_rng(cfg.seed)
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        part=summary[summary.condition.eq(condition)]
        for marker,record in zip(markers,recordings.itertuples()):
            group=part[part.recording_id.eq(record.recording_id)].iloc[rng.permutation(len(part[part.recording_id.eq(record.recording_id)]))]
            if fraction:
                im=ax.scatter(group.display_ap_mm,group.dv_mm,c=group.e2_fraction,cmap=fraction_cmap,vmin=0,vmax=1,s=10,marker=marker,linewidths=0,alpha=.9,plotnonfinite=True)
            else:
                ax.scatter(group.display_ap_mm,group.dv_mm,c=group.dominant_cluster.map(palette),s=10,marker=marker,linewidths=0,alpha=.85)
            # Label the projection of each recording rather than implying one shared slice.
            low=group.loc[group.dv_mm.idxmax()]
            ax.annotate(record.session[5:],(low.ap_mm,low.dv_mm),xytext=(0,-1 if low.dv_mm<5 else 9),textcoords='offset points',ha='center',va='top',fontsize=8,color='#444444')
        assigned=part.dominant_cluster.value_counts()
        ax.set(title=f'{condition.replace("_"," · ").upper()}\nE1: {assigned.get(1,0)} · E2: {assigned.get(2,0)} · tied/unassigned: {assigned.get(0,0)}',
               xlabel='CCF anterior–posterior position (mm)',ylabel='CCF dorsal–ventral position (mm)',
               xlim=(3.65,7.85),ylim=(6.75,2.8))
        ax.set_aspect('equal');ax.grid(alpha=.12);ax.spines[['top','right']].set_visible(False)
    handles=[Line2D([],[],marker=m,color='#555555',linestyle='None',markersize=6,label=f'{r.session} · animal {r.animal}') for m,r in zip(markers,recordings.itertuples())]
    if not fraction:
        handles=[Line2D([],[],marker='o',color=palette[k],linestyle='None',markersize=7,label=v) for k,v in [(1,'E1'),(2,'E2'),(0,'Tie / no active trial')]]+handles
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.93),ncol=4 if fraction else 3,frameon=False,fontsize=9)
    fig.suptitle('All four model recordings · sagittal projection of CP/ACB neurons\n'+('Color = fraction of active trials assigned to E2' if fraction else 'Color = most frequent embedding cluster within each trial condition'),fontsize=17,y=.985)
    if fraction:
        fig.colorbar(im,cax=fig.add_axes([.91,.28,.015,.43]),label='Fraction of active trials in E2 (0 = all E1; 1 = all E2)')
    fig.subplots_adjust(left=.08,right=.88 if fraction else .95,top=.83,bottom=.14,wspace=.22,hspace=.25)
    fig.text(.07,.035,'1,134 CP/ACB single- and multi-units; all four model recordings. April 8 and the anatomy-unlabeled December 18 are excluded.\n'
             'Same December 10 cluster centers transferred to every session; separate clustering per condition, so E labels need not match across panels.\n'
             'Each dot is one neuron. Membership can change across trials; this summarizes active −1 to +1 s cue-window embeddings only.\n'
             'AP–DV projection collapses both hemispheres and all ML coordinates; this is not a single atlas slice. Stored CCF coordinates / 1,000.\n'
             f'Co-located units receive AP display offsets of at most {1000*cfg.duplicate_site_ap_jitter_mm:g} µm; DV and source coordinates are unchanged.',fontsize=9)
    fig.savefig(output/('sagittal_cluster_fraction.png' if fraction else 'sagittal_embedding_clusters.png'),dpi=220);plt.close(fig)


def plot_sessions(cfg):
    """One dot per recorded neuron, with dorsal up and session colors."""
    output=Path(cfg.output)
    table=pd.read_csv(output/'neuron_cluster_anatomy.csv',dtype={'animal':str})
    fields=['session','animal','ap_mm','dv_mm','ml_mm','display_ap_mm']
    assert (table.groupby('global_unit_id')[fields].nunique()==1).all().all()
    units=table.drop_duplicates('global_unit_id').copy()
    sessions=sorted(units.session.unique())
    colors=dict(zip(sessions,['#2878b5','#e1812c','#359567','#9467bd']))
    draw=units.sample(frac=1,random_state=cfg.seed)
    fig,ax=plt.subplots(figsize=(11,8))
    ax.scatter(draw.display_ap_mm,draw.dv_mm,c=draw.session.map(colors),s=15,alpha=.8,linewidths=0)
    ax.set(xlim=(3.65,7.85),ylim=(6.75,2.8),aspect='equal',
           xlabel='Anterior–posterior position · CCF (mm)',
           ylabel='Dorsal–ventral position · CCF (mm)')
    ax.text(.02,.98,'DORSAL ↑',transform=ax.transAxes,va='top',fontsize=11,fontweight='bold',color='#344455')
    ax.text(.02,.02,'VENTRAL ↓',transform=ax.transAxes,va='bottom',fontsize=11,fontweight='bold',color='#344455')
    ax.grid(alpha=.12);ax.spines[['top','right']].set_visible(False)
    handles=[]
    for session in sessions:
        group=units[units.session.eq(session)]
        handles.append(Line2D([],[],marker='o',linestyle='None',color=colors[session],markersize=7,
                       label=f'{session}\nAnimal {group.animal.iloc[0]} · {len(group)} neurons'))
    ax.legend(handles=handles,title='Recording session',bbox_to_anchor=(1.03,.96),loc='upper left',
              frameon=False,labelspacing=1.5,fontsize=10,title_fontsize=11)
    fig.suptitle('Recorded CP/ACB neurons · sagittal projection',fontsize=19,y=.96)
    fig.text(.46,.91,f'{len(units):,} neurons across {len(sessions)} sessions · one dot per neuron',ha='center',fontsize=12,color='#536273')
    fig.subplots_adjust(left=.10,right=.74,top=.86,bottom=.16)
    fig.text(.10,.055,'Anterior–posterior × dorsal–ventral projection; medial–lateral position is collapsed.\n'
             f'Co-located units are spread horizontally by up to {1000*cfg.duplicate_site_ap_jitter_mm:g} µm for visibility.',fontsize=10,color='#536273')
    assert ax.yaxis_inverted()
    fig.savefig(output/'sagittal_neurons_by_session.png',dpi=220);plt.close(fig)
    print(f'Saved one panel with {len(units)} unique neurons, dorsal up, colored by session.')


def run(cfg):
    output=Path(cfg.output);(output/'cache').mkdir(parents=True,exist_ok=True)
    pooled=OmegaConf.load(Path(cfg.pooled_trials)/'config.yaml')
    assert sha256(Path(pooled.checkpoint))==pooled.checkpoint_sha256
    checkpoint=torch.load(pooled.checkpoint,map_location='cpu',weights_only=False)
    training=OmegaConf.create(checkpoint['config'])
    torch.set_num_threads(cfg.cpu_threads)
    model=PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'],strict=True)
    trials=pd.read_csv(Path(cfg.pooled_trials)/'coordinates.csv',dtype={'animal':str})
    trials['condition']=np.where(trials.animal_response.eq(0),'left','right')+np.where(trials.rewarded.eq(1),'_reward','_omission')
    dynamic=np.load(Path(cfg.pooled_trials)/'cache/dynamic_latents.npy')
    with np.load(Path(cfg.cluster_source)/'cache/centroids.npz') as data:
        centers={condition:data[condition].astype(float) for condition in CONDITIONS}
    assert all(center.shape==(2,128) for center in centers.values())
    all_points=[];all_summaries=[]
    with threadpool_limits(limits=cfg.cpu_threads):
        for recording_id,part in trials.groupby('recording_id',sort=False):
            units,vectors,counts,state=recording_embeddings(cfg,pooled,checkpoint,training,recording_id,part,model)
            np.testing.assert_allclose(state,dynamic[part.index],rtol=2e-5,atol=2e-5)
            points,summary=classify(part.reset_index(drop=True),units,vectors,counts,centers,recording_id,cfg)
            assert np.isfinite(summary[['ap_mm','dv_mm','ml_mm']]).all().all()
            all_points.append(points);all_summaries.append(summary)
            print(f'{recording_id}: assigned {len(points):,} neuron–trial embeddings; {len(units)} anatomical units',flush=True)
    points=pd.concat(all_points,ignore_index=True);summary=pd.concat(all_summaries,ignore_index=True)
    # The transferred classifier must reproduce every label in the original UMAP.
    original=pd.read_csv(Path(cfg.cluster_source)/'point_assignments.csv')
    dec10=points[points.recording_id.str.startswith('745502_2024-12-10')]
    joined=original.merge(dec10,on=['condition','unit_id','stored_trial_index'],validate='one_to_one',suffixes=('_old','_new'))
    assert len(joined)==len(original)
    np.testing.assert_array_equal(joined.embedding_cluster_old,joined.embedding_cluster_new)
    points.to_csv(output/'trial_cluster_assignments.csv',index=False)
    summary.to_csv(output/'neuron_cluster_anatomy.csv',index=False)
    plot_anatomy(cfg,summary);plot_anatomy(cfg,summary,fraction=True)
    table=summary.groupby(['session','condition']).agg(neurons=('unit_id','size'),e1=('dominant_cluster',lambda x:int((x==1).sum())),e2=('dominant_cluster',lambda x:int((x==2).sum())),
                      median_dominant_fraction=('dominant_fraction','median'),both_clusters=('e2_fraction',lambda x:int(((x>0)&(x<1)).sum())))
    table.to_csv(output/'session_cluster_summary.csv')
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings.update(checkpoint_sha256=pooled.checkpoint_sha256,centroids_sha256=sha256(Path(cfg.cluster_source)/'cache/centroids.npz'),
                    original_umap_points_verified=len(original),anatomical_units=summary.global_unit_id.nunique(),
                    assignment='Euclidean nearest fixed December 10 KMeans centroid in phase-normalized 128D; no reclustering',
                    summary='One modal cluster per neuron and condition across nonzero-spike cue windows; ties unassigned')
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    print(table.to_string(),flush=True)
    print(f'Original UMAP: reproduced all {len(original):,} cluster labels exactly',flush=True)
