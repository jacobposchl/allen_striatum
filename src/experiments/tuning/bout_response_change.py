"""Within-condition response variation across chronological trial groups."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr,rankdata

from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def block_variation(curves, groups):
    means=np.stack([curves[g].mean(0) for g in groups])
    variances=np.stack([curves[g].var(0,ddof=1)/len(g) for g in groups])
    observed=means.var(0,ddof=1)
    # Expected contribution of independent block-mean estimation noise to sample variance.
    excess=observed-variances.mean(0)
    return means,observed,excess


def run(cfg):
    source=Path(cfg.source);output=Path(cfg.output);(output/'cache').mkdir(parents=True,exist_ok=True)
    units=pd.read_csv(source/'units.csv')
    order=pd.read_csv(source/'psth_reference_598_row_order_shared_embedding.csv')
    pairs=pd.read_csv(source/'psth_selected_unit_bouts.csv')
    events=pd.read_csv(source/'psth_bout_events.csv').set_index('event_index')
    with np.load(source/'cache/bout_onset_trial_psth.npz') as cache:
        expected=cache['mean_rate_hz'];offsets=cache['offsets_s']
    dt=float(cfg.bin_size_s);smooth=int(cfg.smooth_bins);half=smooth//2
    edges=offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    shape=expected.shape
    changes={name:np.full(shape,np.nan) for name in ['excess_sd_hz','excess_sd_scaled','observed_sd_hz','early_late_hz','early_late_scaled']}
    rows=[];blocks=[];trial_cache={}
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        event_edges=events.onset_s.to_numpy()[:,None]+edges
        for u in order.unit_index.unique():
            spikes=rec.spikes(int(units.iloc[u].source_unit_row))-origin
            counts=np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            peri=np.lib.stride_tricks.sliding_window_view(counts,smooth,axis=1).mean(-1)/dt
            for c,condition in enumerate(CONDITIONS):
                info=order[order.unit_index.eq(u)&order.condition.eq(condition)]
                if info.empty: continue
                matched=pairs[pairs.unit_index.eq(u)&pairs.condition.eq(condition)].copy()
                # Keep the established unit-specific eligible bouts and trials.
                assert not matched.event_index.duplicated().any()
                chronological=matched.groupby('trial_index').event_index.apply(lambda a:events.loc[a,'onset_s'].min()).sort_values()
                trials=chronological.index.to_numpy()
                curves=np.stack([peri[matched.loc[matched.trial_index.eq(t),'event_index'].to_numpy()].mean(0) for t in trials])
                np.testing.assert_allclose(curves.mean(0),expected[c,u],rtol=1e-6,atol=1e-5)
                groups=np.array_split(np.arange(len(trials)),max(2,len(trials)//int(cfg.trials_per_group)))
                assert min(map(len,groups))>=2
                means,observed,excess=block_variation(curves,groups)
                # Shape variation removes each trial's overall peri-event firing level.
                _,_,shape_excess=block_variation(curves-curves.mean(1,keepdims=True),groups)
                scale=curves.std(ddof=1)
                n_end=max(1,int(np.floor(len(trials)*cfg.early_late_fraction)))
                delta=curves[-n_end:].mean(0)-curves[:n_end].mean(0)
                changes['observed_sd_hz'][c,u]=np.sqrt(observed)
                changes['excess_sd_hz'][c,u]=np.sqrt(np.maximum(excess,0))
                changes['early_late_hz'][c,u]=delta
                if scale>1e-9:
                    changes['excess_sd_scaled'][c,u]=changes['excess_sd_hz'][c,u]/scale
                    changes['early_late_scaled'][c,u]=delta/scale
                trial_cache[f'{condition}_{int(units.id.iloc[u])}_rates']=curves.astype(np.float32)
                trial_cache[f'{condition}_{int(units.id.iloc[u])}_ids']=trials
                for b,g in enumerate(groups):
                    blocks.append(dict(condition=condition,unit_id=int(units.id.iloc[u]),group=b,trials=len(g),
                                       first_trial=int(trials[g[0]]),last_trial=int(trials[g[-1]]),
                                       start_min=float(chronological.iloc[g[0]])/60,end_min=float(chronological.iloc[g[-1]])/60))
                rows.append(dict(condition=condition,unit_id=int(units.id.iloc[u]),unit_index=u,embedding_score=float(info.embedding_score.iloc[0]),
                                 trials=len(trials),groups=len(groups),early_late_trials=n_end,trial_rate_sd_hz=scale,mean_rate_hz=curves.mean(),
                                 excess_rms_scaled=np.sqrt(max(float(excess.mean()),0))/scale if scale>1e-9 else np.nan,
                                 shape_excess_rms_scaled=np.sqrt(max(float(shape_excess.mean()),0))/scale if scale>1e-9 else np.nan,
                                 early_late_rms_scaled=np.sqrt(np.mean(delta**2))/scale if scale>1e-9 else np.nan))
    metrics=pd.DataFrame(rows)
    associations=[]
    for condition in CONDITIONS:
        part=metrics[metrics.condition.eq(condition)]
        for metric in ['excess_rms_scaled','shape_excess_rms_scaled','early_late_rms_scaled']:
            valid=part[['embedding_score',metric,'mean_rate_hz','trials']].dropna()
            rho=spearmanr(valid.embedding_score,valid[metric]).statistic
            # Descriptive partial rank association adjusts for rate and trial count.
            nuisance=np.column_stack([np.ones(len(valid)),rankdata(valid.mean_rate_hz),rankdata(valid.trials)])
            residual=[]
            for column in ['embedding_score',metric]:
                ranks=rankdata(valid[column]);residual.append(ranks-nuisance@np.linalg.lstsq(nuisance,ranks,rcond=None)[0])
            partial=np.corrcoef(*residual)[0,1]
            associations.append(dict(condition=condition,measure=metric,neurons=len(valid),spearman=rho,rate_trial_adjusted_rank_correlation=partial))
    for mode in ['excess_sd_scaled','early_late_scaled']:
        plot(cfg,order,units,changes[mode],offsets,mode)
    metrics.to_csv(output/'neuron_change_metrics.csv',index=False)
    pd.DataFrame(blocks).to_csv(output/'trial_group_support.csv',index=False)
    pd.DataFrame(associations).to_csv(output/'axis_change_associations.csv',index=False)
    np.savez_compressed(output/'cache/change_heatmaps.npz',offsets_s=offsets,**changes)
    np.savez_compressed(output/'cache/per_trial_responses.npz',offsets_s=offsets,**trial_cache)
    OmegaConf.save(cfg,output/'config.yaml')
    print(pd.DataFrame(associations).round(3).to_string(index=False))
    print(metrics.groupby('condition').agg(units=('unit_id','size'),min_trials=('trials','min'),median_groups=('groups','median'),median_variation=('excess_rms_scaled','median')).to_string())


def plot(cfg,order,units,values,offsets,mode):
    magnitude=mode=='excess_sd_scaled'
    valid=values[np.isfinite(values)]
    limit=float(np.percentile(abs(valid),cfg.color_percentile))
    fig,axes=plt.subplots(2,2,figsize=(14,11),sharex=True)
    names=['CP','ACB','D1','D2','Unlabeled'];colors=['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    cmap=plt.get_cmap('magma' if magnitude else 'RdBu_r').copy();cmap.set_bad('#dddddd')
    for c,(condition,ax) in enumerate(zip(CONDITIONS,axes.ravel())):
        part=order[order.condition.eq(condition)].sort_values('row_rank')
        assert part.embedding_score.is_monotonic_decreasing
        ids=part.unit_index.to_numpy();np.testing.assert_array_equal(part.unit_id,units.iloc[ids].id)
        im=ax.imshow(values[c,ids],aspect='auto',interpolation='nearest',cmap=cmap,vmin=0 if magnitude else -limit,vmax=limit,
                     extent=[offsets[0]-.025,offsets[-1]+.025,len(ids),0])
        for x,col,labels,palette in [(-.08,'ccf_acronym',names[:2],colors[:2]),(-.045,'label',names[2:],colors[2:])]:
            codes=units.iloc[ids][col].map({v:i for i,v in enumerate(labels)});assert codes.notna().all()
            strip=ax.inset_axes([x,0,.025,1]);strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',
                      cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels)-.5);strip.set_axis_off()
        ax.axvline(0,color='white' if magnitude else 'black',ls='--',lw=.8)
        ticks=np.array([0,len(ids)//2,len(ids)-1])
        ax.set(yticks=ticks+.5,yticklabels=ticks+1,xlim=(-1,3),xticks=[-1,0,1,2,3],
               xlabel='Time from licking-bout onset (s)',ylabel='Shared-axis rank · high → low',
               title=f'{condition.replace("_"," · ").upper()} · {len(ids)} neurons')
        ax.tick_params(axis='y',pad=40,length=0)
    fig.suptitle('December 10 · '+('Response variation across chronological trial groups' if magnitude else 'Change in response: late trials − early trials'),fontsize=18)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],loc='upper center',bbox_to_anchor=(.5,.95),ncol=5,frameon=False)
    fig.subplots_adjust(left=.14,right=.87,top=.87,bottom=.17,hspace=.32,wspace=.4)
    label=('Excess across-group SD / trial-level firing SD' if magnitude else '(Late − early mean firing) / trial-level firing SD')
    fig.colorbar(im,cax=fig.add_axes([.92,.28,.015,.45]),label=label,extend='max' if magnitude else 'both')
    method=('Groups: ~10 successive eligible trials of the same condition. Estimated block-mean sampling variance subtracted before square root.\n'
            'Bright = greater variation beyond estimated trial noise; dark = little estimated excess. Zero does not prove stability.\n' if magnitude else
            'First versus last third of each neuron’s eligible trials in the condition; equal trial weights.\n'
            'Red = higher firing late; blue = lower firing late. Changes that reverse can cancel in this view.\n')
    fig.text(.08,.045,method+
             'Same neuron rows, selected bouts, and shared-axis order as the preceding December 10 PSTHs. No sorting by these changes.\n'
             'Scale: one firing-rate SD across all eligible trials and peri-event bins for each neuron/condition; not a new z-score of this map.\n'
             '50-ms bins; 150-ms smoothing. Shared color limits at the pooled 99th percentile; saturated extremes retained.',fontsize=9)
    fig.savefig(Path(cfg.output)/f'bout_response_change_{mode}.png',dpi=180);plt.close(fig)
