"""Transfer a fixed neuron-embedding axis to another annotated recording."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.models.population_forecast import PopulationForecastNuCLR
from src.experiments.forecasting.cue_trial import cue_counts
from src.experiments.forecasting.neuron_geometry_data import extract
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(cfg):
    require_compute()
    output=Path(cfg.output);(output/'cache').mkdir(parents=True,exist_ok=True)
    pooled=Path(cfg.pooled_trials)
    saved=OmegaConf.load(pooled/'config.yaml')
    source_extraction=OmegaConf.load(Path(cfg.reference_extraction)/'cache/extraction.yaml')
    checkpoint_hash=sha256(Path(saved.checkpoint))
    assert checkpoint_hash==saved.checkpoint_sha256==source_extraction.checkpoint_sha256
    axis_hash=sha256(Path(cfg.reference_direction))
    with np.load(cfg.reference_direction) as axis:
        coefficient=axis['coefficient'];intercept=float(axis['intercept'])
    assert coefficient.shape==(128,) and np.isfinite(coefficient).all()
    checkpoint=torch.load(saved.checkpoint,map_location='cpu',weights_only=False)
    training=OmegaConf.create(checkpoint['config'])
    torch.set_num_threads(cfg.cpu_threads)
    assert training.model.time_bins==50 and training.bin_size_s==.02
    if cfg.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    all_trials=pd.read_csv(pooled/'coordinates.csv')
    trials=all_trials[all_trials.recording_id.eq(cfg.recording_id)].copy().reset_index(drop=True)
    assert len(trials) and not trials.stored_trial_index.duplicated().any()
    trials['condition']=[('left' if s==0 else 'right')+('_reward' if r else '_omission') for s,r in zip(trials.animal_response,trials.rewarded)]
    dt=float(cfg.bin_size_s);half=int(cfg.smooth_bins)//2
    offsets=-cfg.before_s+np.arange(round((cfg.before_s+cfg.after_s)/dt)+1)*dt
    edges=offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    with Recording(cfg.recording) as rec:
        _,units=selected_units(rec,training.regions,training.sorting)
        expected=checkpoint['recordings'][cfg.recording_id]
        assert units.source_unit_row.to_list()==list(expected['source_unit_rows'])
        assert rec.identity==saved.sources[cfg.recording_id].source_identity
        audited,_=audit_trials(rec)
        audited=audited.set_index('stored_trial_index').loc[trials.stored_trial_index]
        assert audited.usable.all()
        np.testing.assert_allclose(audited.goCue_start_time,trials.goCue_start_time)
        np.testing.assert_array_equal(audited.animal_response,trials.animal_response)
        np.testing.assert_array_equal(audited.rewarded,trials.rewarded)
        origin=float(rec.info['origin_s']);bounds=rec.intervals('behavior')-origin
        counts=cue_counts(rec,units,trials.goCue_start_time.to_numpy(),50,.02)
        phase_counts=counts.reshape(len(trials),len(units),2,50).sum(-1).transpose(0,2,1)
        contacts=np.sort(np.concatenate([rec.events(side+'_lick')-origin for side in ['left','right']]))
        onsets=contacts[np.r_[True,np.diff(contacts)>cfg.bout_gap_s]]
        events=[]
        for i,tr in enumerate(trials.itertuples()):
            for t in onsets[(onsets>=tr.goCue_start_time)&(onsets<tr.stop_time)]:
                if any(t+edges[0]>=a and t+edges[-1]<=b for a,b in bounds):
                    events.append(dict(condition=tr.condition,trial_row=i,stored_trial_index=tr.stored_trial_index,onset_s=t))
        events=pd.DataFrame(events).sort_values('onset_s').reset_index(drop=True)
        if events.empty:
            raise ValueError('No behavior-contained bouts in the selected trials')
        assert not events.onset_s.duplicated().any()
        print(f'April 9: {len(units)} units, {len(trials)} valid choice trials, {len(events)} eligible bout onsets',flush=True)
        signature=dict(checkpoint_sha256=checkpoint_hash,source_identity=rec.identity,
                       pooled_trials_sha256=sha256(pooled/'coordinates.csv'),recording_id=cfg.recording_id,
                       feature='L2-normalize each 128D phase; average pre/post cue; L2-normalize the mean; full CP/ACB population')
        cache=output/'cache/trial_embeddings.npz'
        if cache.exists():
            assert OmegaConf.to_container(OmegaConf.load(output/'cache/extraction.yaml'))==signature
            with np.load(cache) as data:
                embeddings=data['embedding'];dynamic=data['dynamic']
                np.testing.assert_array_equal(data['unit_id'],units.id)
                np.testing.assert_array_equal(data['stored_trial_index'],trials.stored_trial_index)
        else:
            model=PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
            model.load_state_dict(checkpoint['model'],strict=True)
            windows=counts.reshape(len(trials),len(units),2,50).transpose(0,2,1,3).reshape(-1,len(units),50)
            print('Extracting neuron embeddings with the unchanged shared encoder',flush=True)
            dynamic,raw=extract(model,windows,np.arange(len(units)),cfg)
            dynamic=dynamic.reshape(len(trials),2,-1)
            raw=raw.reshape(len(trials),2,len(units),128)
            assert np.isfinite(raw).all() and (np.linalg.norm(raw,axis=-1)>0).all()
            raw/=np.linalg.norm(raw,axis=-1,keepdims=True)
            embeddings=raw.mean(1)
            embeddings/=np.linalg.norm(embeddings,axis=-1,keepdims=True)
            np.savez_compressed(cache,embedding=embeddings,dynamic=dynamic,unit_id=units.id.to_numpy(),stored_trial_index=trials.stored_trial_index.to_numpy())
            OmegaConf.save(OmegaConf.create(signature),output/'cache/extraction.yaml')
            del model,raw,windows
        np.testing.assert_allclose(np.linalg.norm(embeddings,axis=-1),1,atol=2e-6)
        scores=embeddings.astype(float)@coefficient+intercept
        # PSTHs include all eligible bouts; zero-spike exclusion applies only to the cue embeddings.
        rate=np.full((4,len(units),len(offsets)),np.nan)
        axis_scores=np.full((4,len(units)),np.nan)
        support=[]
        event_edges=events.onset_s.to_numpy()[:,None]+edges
        for u,unit in enumerate(units.itertuples()):
            spikes=rec.spikes(int(unit.source_unit_row))-origin
            event_counts=np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            peri=np.lib.stride_tricks.sliding_window_view(event_counts,int(cfg.smooth_bins),axis=1).mean(-1)/dt
            for c,condition in enumerate(CONDITIONS):
                ids=np.flatnonzero(events.condition.eq(condition))
                event_trials=events.trial_row.to_numpy()[ids]
                unique=np.unique(event_trials)
                if len(unique)<cfg.minimum_bout_trials:
                    continue
                rate[c,u]=np.stack([peri[ids[event_trials==t]].mean(0) for t in unique]).mean(0)
                active=unique[phase_counts[unique,:,u].sum(1)>0]
                if len(active):
                    axis_scores[c,u]=scores[active,u].mean()
                support.append(dict(condition=condition,unit_index=u,unit_id=int(unit.id),
                                    trials=len(unique),bouts=len(ids),embedding_trials=len(active),
                                    axis_score=axis_scores[c,u],region=unit.ccf_acronym,cell_label=unit.label,
                                    mean_rate_hz=rate[c,u].mean(),peak_time_s=offsets[np.argmax(rate[c,u])]))
        identity=rec.identity
    assert sha256(Path(cfg.reference_direction))==axis_hash
    table=pd.DataFrame(support)
    defined=np.isfinite(rate).all(-1)
    centered=rate[defined]-rate[defined].mean(-1,keepdims=True)
    scale=rate[defined].std(-1,keepdims=True)
    z=np.full_like(rate,np.nan)
    z[defined]=np.divide(centered,scale,out=np.full_like(centered,np.nan),where=scale>1e-9)
    units.to_csv(output/'units.csv',index=False);trials.to_csv(output/'trials.csv',index=False)
    events.to_csv(output/'bout_events.csv',index=False)
    np.savez_compressed(output/'cache/bout_psth.npz',mean_rate_hz=rate,row_zscore=z,offsets_s=offsets,
                        axis_scores=axis_scores,trial_axis_scores=scores,cue_phase_counts=phase_counts)
    plot(cfg,units,table,z,offsets)
    meta=OmegaConf.to_container(cfg,resolve=True)
    meta.update(checkpoint_sha256=checkpoint_hash,direction_sha256=axis_hash,source_identity=identity,
                selection='All selected CP/ACB SUA+MUA; >=5 valid bout trials per condition; no lick-correlation or timing-cluster selection',
                transfer='Fixed December 10 direction; encoder trained on both sessions; no target-session fitting')
    OmegaConf.save(OmegaConf.create(meta),output/'config.yaml')
    print(table.groupby('condition').agg(units=('unit_id','size'),trials=('trials','first'),bouts=('bouts','first'),scored=('axis_score','count'),median_score=('axis_score','median')).to_string())
    print('Anatomy:',units.ccf_acronym.value_counts().to_dict(),'Labels:',units.label.value_counts().to_dict(),flush=True)


def plot(cfg,units,table,z,offsets):
    output=Path(cfg.output)
    fig=plt.figure(figsize=(14,12))
    grid=fig.add_gridspec(2,2,left=.14,right=.86,top=.86,bottom=.17,hspace=.36,wspace=.42)
    names=['CP','ACB','D1','D2','Unlabeled'];colors=['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
    score_limit=max(1,float(table.axis_score.abs().max())*1.05)
    ordered=[]
    for c,condition in enumerate(CONDITIONS):
        part=table[table.condition.eq(condition)].sort_values(['axis_score','unit_id'],ascending=[False,True],na_position='last').copy()
        if part.empty:
            raise ValueError(f'Insufficient trial support for {condition}')
        part['row_rank']=np.arange(1,len(part)+1);ordered.append(part)
        rows=part.unit_index.to_numpy()
        np.testing.assert_array_equal(part.unit_id,units.iloc[rows].id)
        assert part.axis_score.dropna().is_monotonic_decreasing
        sub=grid[c//2,c%2].subgridspec(2,1,height_ratios=[1,5],hspace=.12)
        top=fig.add_subplot(sub[0]);ax=fig.add_subplot(sub[1],sharex=top)
        scored=part[part.axis_score.notna()]
        quartile=max(1,len(scored)//4)
        top.plot(offsets,np.nanmean(z[c,scored.unit_index.iloc[:quartile]],axis=0),color='#ae3e35',label='Highest 25%')
        top.plot(offsets,np.nanmean(z[c,scored.unit_index.iloc[-quartile:]],axis=0),color='#28628f',label='Lowest 25%')
        top.axvline(0,color='black',ls='--',lw=.7)
        top.set(ylabel='Mean z',title=f'{condition.replace("_"," · ").upper()} · {len(part)} neurons\n{int(part.trials.iloc[0])} trials · {int(part.bouts.iloc[0])} bouts')
        top.tick_params(labelbottom=False)
        if c==0: top.legend(loc='upper right',fontsize=7,frameon=False)
        im=ax.imshow(z[c,rows],aspect='auto',interpolation='nearest',cmap=cmap,vmin=-2.5,vmax=2.5,
                     extent=[offsets[0]-.025,offsets[-1]+.025,len(part),0])
        for x,col,labels,palette in [(-.08,'region',names[:2],colors[:2]),(-.045,'cell_label',names[2:],colors[2:])]:
            codes=part[col].map({v:i for i,v in enumerate(labels)})
            assert codes.notna().all()
            strip=ax.inset_axes([x,0,.025,1]);strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',
                    cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels)-.5);strip.set_axis_off()
        side=ax.inset_axes([1.02,0,.13,1])
        side.plot(part.axis_score,np.arange(len(part))+.5,color='#333333',lw=1)
        side.axvline(0,color='#aaaaaa',lw=.6)
        side.set(xlim=(-score_limit,score_limit),ylim=(len(part),0),xticks=[-1,0,1],yticks=[],xlabel='Score')
        side.tick_params(labelsize=8)
        unscored=part.axis_score.isna().sum()
        if unscored: ax.axhline(len(part)-unscored,color='black',lw=1)
        ax.axvline(0,color='black',ls='--',lw=.8)
        ticks=np.array([0,len(part)//2,len(part)-1])
        ax.set(yticks=ticks+.5,yticklabels=ticks+1,xlim=(-cfg.before_s,cfg.after_s),xticks=[-1,0,1,2,3],
               xlabel='Time from licking-bout onset (s)',ylabel='Neuron rank · shared direction high → low')
        ax.tick_params(axis='y',pad=40,length=0)
    fig.suptitle('April 9 · animal 754313 · bout-onset PSTHs\nOrdered by the fixed December 10 embedding direction',fontsize=17)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],
               loc='upper center',bbox_to_anchor=(.5,.94),ncol=5,frameon=False)
    fig.colorbar(im,cax=fig.add_axes([.94,.3,.014,.42]),label='Within-row z-score of trial-averaged firing rate',extend='both')
    fig.text(.08,.04,'Same trained encoder and December 10 axis; no fitting or rotation on April 9. Higher score at top in every condition.\n'
             'All confirmed CP/ACB single- and multi-units; no target-session lick-correlation selection. Unscored rows go last.\n'
             'Bout onset: >0.5 s without either-spout licking; onset within go cue → trial end; full −1 to +3 s inside behavior.\n'
             'Average bouts within each trial, then weight trials equally. 50-ms bins; 150-ms smoothing; row z-scores over shown window.\n'
             'Scores average nonzero-spike cue-window embeddings over the contributing trials. Top traces: highest/lowest score quartiles.\n'
             'The encoder was trained on both sessions; this tests transfer of the response-ordering direction, not an unseen-session encoder.',fontsize=9)
    fig.savefig(output/'apr09_bout_psth_dec10_direction.png',dpi=180);plt.close(fig)
    pd.concat(ordered).to_csv(output/'psth_row_order.csv',index=False)
