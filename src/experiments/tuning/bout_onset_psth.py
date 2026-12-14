"""Equal-trial-weight PSTHs using each unit's supported bout-onset lag windows."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(cfg):
    output=Path(cfg.output)
    units=pd.read_csv(output/'units.csv')
    membership=pd.read_csv(output/'cluster_membership.csv')
    with np.load(output/'cache/profiles.npz') as cache:
        lag,starts,stops=cache['lag'],cache['starts'],cache['stops']
        offsets=cache['lags']
    dt=float(cfg.bin_size_s); half=int(cfg.smooth_bins)//2
    # Extra bins support centered 150-ms smoothing without padding artifacts.
    relative_edges=offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    bouts=[]
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s']); bounds=rec.intervals('behavior')-origin
        trials,_=audit_trials(rec)
        trials=trials.loc[trials.usable & trials.animal_response.isin([0,1])]
        contacts=np.sort(np.concatenate([rec.events(side+'_lick')-origin for side in ['left','right']]))
        onsets=contacts[np.r_[True,np.diff(contacts)>cfg.bout_gap_s]]
        for tr in trials.itertuples():
            selected=onsets[(onsets>=tr.goCue_start_time)&(onsets<tr.stop_time)]
            for time in selected:
                if not any(time+relative_edges[0]>=a and time+relative_edges[-1]<=b for a,b in bounds):
                    continue
                condition=('left' if tr.animal_response==0 else 'right')+('_reward' if tr.rewarded else '_omission')
                bouts.append(dict(condition=condition,trial_index=int(tr.stored_trial_index),onset_s=time))
        events=pd.DataFrame(bouts).sort_values('onset_s').reset_index(drop=True)
        event_edges=events.onset_s.to_numpy()[:,None]+relative_edges
        peri=np.empty((len(events),len(units),len(offsets)),np.float32)
        for u,source in enumerate(units.source_unit_row):
            spikes=rec.spikes(int(source))-origin
            count=np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            peri[:,u]=np.lib.stride_tricks.sliding_window_view(count,int(cfg.smooth_bins),axis=1).mean(-1)/dt
    events.to_csv(output/'psth_bout_events.csv',index_label='event_index')
    mean_rates=np.full((4,len(units),len(offsets)),np.nan)
    summary=[]; selected_pairs=[]; row_orders=[]
    for c,condition in enumerate(CONDITIONS):
        part=membership.loc[membership.condition.eq(condition)&membership.cluster.gt(0)].copy()
        part['median_lag']=np.nanmedian(lag[c,part.unit_index],axis=1)
        part=part.sort_values(['cluster','median_lag'])
        row_orders.append(part)
        event_ids=np.flatnonzero(events.condition.eq(condition))
        event_times=events.onset_s.to_numpy()[event_ids]
        in_windows=(event_times[:,None]>=starts)&(event_times[:,None]<stops)
        trial_ids=events.trial_index.to_numpy()[event_ids]
        for group,group_rows in part.groupby('cluster'):
            group_units=group_rows.unit_index.to_numpy()
            dot_windows=np.isfinite(lag[c,group_units]).sum(axis=0)>=3
            for u in group_units:
                usable_windows=dot_windows & np.isfinite(lag[c,u])
                selected=in_windows[:,usable_windows].any(axis=1)
                ids=event_ids[selected]; trial=trial_ids[selected]
                # Boolean union de-duplicates events in overlapping windows.
                assert len(ids)==len(np.unique(ids))
                unique_trials=np.unique(trial)
                if len(ids):
                    trial_means=np.stack([peri[ids[trial==t],u].mean(axis=0) for t in unique_trials])
                    mean_rates[c,u]=trial_means.mean(axis=0)
                    for e,t in zip(ids,trial):
                        selected_pairs.append(dict(condition=condition,unit_index=u,unit_id=int(units.id.iloc[u]),
                                                   event_index=int(e),trial_index=int(t)))
                summary.append(dict(condition=condition,cluster=int(group),unit_index=int(u),unit_id=int(units.id.iloc[u]),
                                    supported_windows=int(usable_windows.sum()),trials=len(unique_trials),bouts=len(ids)))
    table=pd.DataFrame(summary)
    table.to_csv(output/'psth_unit_support.csv',index=False)
    pd.DataFrame(selected_pairs).to_csv(output/'psth_selected_unit_bouts.csv',index=False)
    defined=np.isfinite(mean_rates).all(axis=-1)
    centered=mean_rates[defined]-mean_rates[defined].mean(axis=-1,keepdims=True)
    scale=mean_rates[defined].std(axis=-1,keepdims=True)
    standardized=np.full_like(mean_rates,np.nan)
    standardized[defined]=np.divide(centered,scale,out=np.zeros_like(centered),where=scale>1e-9)
    # Preserve shape-similarity order within each original timing cluster.
    for c,part in enumerate(row_orders):
        curves=standardized[c,part.unit_index.to_numpy()]
        if not np.isfinite(curves).all():
            raise ValueError('Cannot order a PSTH row without a defined response')
        norms=np.linalg.norm(curves,axis=1,keepdims=True)
        normalized=np.divide(curves,norms,out=np.zeros_like(curves),where=norms>1e-9)
        distance=np.clip(1-normalized@normalized.T,0,2)
        distance=(distance+distance.T)/2
        np.fill_diagonal(distance,0)
        order=leaves_list(linkage(squareform(distance,checks=False),method='average',optimal_ordering=True))
        row_orders[c]=part.iloc[order].sort_values('cluster',kind='stable').copy()
    np.savez_compressed(output/'cache/bout_onset_trial_psth.npz',mean_rate_hz=mean_rates,
                        row_zscore=standardized,offsets_s=offsets)
    for name,values in [('row_zscore',standardized),('rate_hz',mean_rates)]:
        fig,axes=plt.subplots(2,2,figsize=(14,11),sharex=True)
        region_names=['CP','ACB'];region_colors=['#c99419','#334b62']
        cell_names=['D1','D2','Unlabeled'];cell_colors=['#7b3294','#008837','#bdbdbd']
        cmap=plt.get_cmap('RdBu_r' if name=='row_zscore' else 'viridis').copy();cmap.set_bad('#dddddd')
        if name=='row_zscore': options=dict(vmin=-2.5,vmax=2.5)
        else: options=dict(vmin=0,vmax=float(np.nanpercentile(mean_rates,99)))
        for c,(part,ax) in enumerate(zip(row_orders,axes.ravel())):
            ids=part.unit_index.to_numpy()
            np.testing.assert_array_equal(part.unit_id.to_numpy(),units.iloc[ids].id.to_numpy())
            for x,column,names,colors in [(-.08,'ccf_acronym',region_names,region_colors),
                                          (-.045,'label',cell_names,cell_colors)]:
                codes=units.iloc[ids][column].map({label:i for i,label in enumerate(names)})
                if codes.isna().any():
                    raise ValueError(f'Unexpected {column} labels in PSTH rows')
                strip=ax.inset_axes([x,0,.025,1])
                strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',
                             cmap=ListedColormap(colors),vmin=-.5,vmax=len(names)-.5,
                             extent=[0,1,len(ids),0])
                strip.set_axis_off()
            ax.tick_params(axis='y',pad=40,length=0)
            im=ax.imshow(values[c,ids],aspect='auto',interpolation='nearest',cmap=cmap,**options,
                         extent=[offsets[0]-dt/2,offsets[-1]+dt/2,len(ids),0])
            ticks=[];labels=[]
            for group in sorted(part.cluster.unique()):
                positions=np.flatnonzero(part.cluster.to_numpy()==group)
                ticks.append((positions[0]+positions[-1]+1)/2)
                labels.append(f'C{group}\nn={len(positions)}')
                if positions[0]: ax.axhline(positions[0],color='black',lw=1)
            ax.axvline(0,color='black',lw=.8,ls='--')
            subset=table.loc[table.condition.eq(CONDITIONS[c])]
            ax.set(yticks=ticks,yticklabels=labels,xlim=(-1,1),xticks=[-1,-.5,0,.5,1],
                   xlabel='Time from licking-bout onset (s)',ylabel='Neurons grouped by onset-timing cluster',
                   title=f'{CONDITIONS[c].replace("_"," · ").upper()}\n{len(ids)} units · median {subset.trials.median():g} trials/unit')
        fig.suptitle('Trial-averaged firing around licking-bout onset',fontsize=18)
        fig.legend(handles=[Patch(facecolor=color,label=label)
                            for label,color in zip(region_names+cell_names,region_colors+cell_colors)],
                   loc='upper center',bbox_to_anchor=(.5,.95),ncol=5,frameon=False,
                   title='Row annotations: region (outer strip) · cell label (inner strip)')
        fig.subplots_adjust(left=.13,right=.87,top=.85,bottom=.16,hspace=.3,wspace=.4)
        cax=fig.add_axes([.91,.26,.017,.48])
        label='Within-row z-score of trial-averaged firing rate' if name=='row_zscore' else 'Trial-averaged firing rate (Hz)'
        fig.colorbar(im,cax=cax,label=label,extend='both' if name=='row_zscore' else 'max')
        fig.text(.09,.045,'Only onsets inside windows where that unit contributed to a plotted cluster dot; ≥3 contributing units per dot.\n'
                 'Onsets within a trial averaged first, then trials equally weighted. Overlapping windows never duplicate an onset.\n'
                 '50-ms bins; 150-ms smoothing. Original timing clusters; previous PSTH-shape similarity order retained within each cluster.\n'
                 + ('Colors standardized across time separately for each trial-averaged neuron row; not baseline z-scores.' if name=='row_zscore'
                    else 'Shared Hz color scale capped at the pooled 99th percentile; brighter values above the cap are saturated.'),fontsize=10)
        fig.savefig(output/f'bout_onset_trial_psth_{name}.png',dpi=180);plt.close(fig)
    print(table.groupby('condition').agg(units=('unit_id','size'),min_trials=('trials','min'),median_trials=('trials','median'),max_trials=('trials','max')).to_string())
