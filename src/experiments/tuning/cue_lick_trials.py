"""Cue-aligned lick-rate heatmaps and mean left/right lick PSTHs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.recording import Recording
from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(embedding_cfg, recording_cfg, before_s=1., after_s=3., bin_s=.05):
    source=Path(embedding_cfg.source)
    output=Path(recording_cfg.output).parent/'cue_lick_trials'
    output.mkdir(exist_ok=True)
    trials=pd.read_csv(source/'trials.csv').sort_values('goCue_start_time').reset_index(drop=True)
    edges=np.linspace(-before_s,after_s,round((before_s+after_s)/bin_s)+1)
    centers=(edges[:-1]+edges[1:])/2
    with Recording(recording_cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        bounds=rec.intervals('behavior')-origin
        cue=trials.goCue_start_time.to_numpy()
        valid=np.zeros(len(trials),bool)
        for start,stop in bounds:
            valid|=(cue-before_s>=start)&(cue+after_s<=stop)
        trials=trials.loc[valid].reset_index(drop=True)
        absolute_edges=trials.goCue_start_time.to_numpy()[:,None]+edges
        counts=[]
        for side in ['left','right']:
            events=np.sort(rec.events(side+'_lick')-origin)
            binned=np.diff(np.searchsorted(events,absolute_edges,side='left'),axis=1)
            # Independent count check across each full half-open display window.
            totals=np.array([np.count_nonzero((events>=a)&(events<b)) for a,b in absolute_edges[:,[0,-1]]])
            np.testing.assert_array_equal(binned.sum(1),totals)
            counts.append(binned)
    counts=np.stack(counts,axis=1)
    rates=counts/bin_s
    total=rates.sum(1)
    trials['condition']=np.where(trials.animal_response.eq(0),'left','right')+np.where(trials.rewarded.eq(1),'_reward','_omission')
    fig=plt.figure(figsize=(16,8))
    grid=fig.add_gridspec(2,4,height_ratios=[1.2,5],left=.065,right=.9,top=.83,bottom=.18,hspace=.12,wspace=.22)
    means=[]
    mean_max=max(rates[trials.condition.eq(c)].mean(0).max() for c in CONDITIONS)
    for col,condition in enumerate(CONDITIONS):
        indices=np.flatnonzero(trials.condition.eq(condition))
        top=fig.add_subplot(grid[0,col]);ax=fig.add_subplot(grid[1,col],sharex=top)
        for side,name,color in [(0,'Left licks','#2878a1'),(1,'Right licks','#d87526')]:
            mean=rates[indices,side].mean(0)
            top.plot(centers,mean,color=color,lw=1.6,label=name)
            means.extend(dict(condition=condition,side=name,time_from_cue_s=float(t),mean_lick_rate_hz=float(v)) for t,v in zip(centers,mean))
        top.set(title=f'{condition.replace("_"," · ").upper()}\n{len(indices)} trials',ylim=(0,mean_max*1.1))
        top.tick_params(labelbottom=False)
        if col==0: top.set_ylabel('Mean licks/s');top.legend(frameon=False,fontsize=8)
        im=ax.imshow(total[indices],origin='lower',aspect='auto',interpolation='nearest',cmap='magma',
                     vmin=0,vmax=2/bin_s,extent=[edges[0],edges[-1],.5,len(indices)+.5])
        ticks=np.unique(np.round(np.linspace(1,len(indices),5)).astype(int))
        ax.set(xlim=(-before_s,after_s),xticks=np.arange(-before_s,after_s+.01,1),yticks=ticks,
               xlabel='Time from cue (s)')
        if col==0: ax.set_ylabel('Trial within condition (chronological)')
        for a in [top,ax]:
            a.axvline(0,color='#60c8c8',ls='--',lw=1)
            a.spines[['top','right']].set_visible(False)
        print(f'{condition}: {len(indices)} trials; {counts[indices].sum()} lick events in displayed windows')
    fig.suptitle('December 10 · cue-aligned licking activity',fontsize=20,y=.96)
    fig.text(.065,.89,'Animal 745502 · 50-ms bins · all lick contacts · no smoothing',fontsize=12,color='#586575')
    fig.colorbar(im,cax=fig.add_axes([.925,.25,.015,.45]),label='Left + right lick rate (licks/s)',extend='max')
    fig.text(.065,.065,'Each heatmap row is one trial: earliest at bottom, latest at top. Heatmaps combine both spouts; upper curves separate left and right.\n'
             'Same usable choice trials as the embedding analysis; no-response/invalid trials excluded. Dashed line = go cue.\n'
             'Windows show all recorded licks from −1 to +3 s, including pre-cue waiting; only fully behavior-contained windows included.\n'
             'Heatmap colors cap at 2 contacts per bin (40/s); mean curves use all recorded contacts without clipping.',fontsize=10)
    fig.savefig(output/'cue_aligned_lick_trials.png',dpi=180);plt.close(fig)
    trials.to_csv(output/'displayed_trials.csv',index=False)
    pd.DataFrame(means).to_csv(output/'mean_lick_psth.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/trial_lick_counts.npz',counts=counts,edges_s=edges,stored_trial_index=trials.stored_trial_index.to_numpy(),sides=np.array(['left','right']))
    print(f'Excluded {np.count_nonzero(~valid)} trials at behavior boundaries')


def plot_neuron_comparison(recording_cfg, reference_id=598):
    """Pair cached lick trials with exact spike counts in the same bins and rows."""
    output=Path(recording_cfg.output).parent/'cue_lick_trials'
    trials=pd.read_csv(output/'displayed_trials.csv')
    with np.load(output/'cache/trial_lick_counts.npz') as cache:
        lick_counts=cache['counts'].sum(1)
        edges=cache['edges_s']
        np.testing.assert_array_equal(trials.stored_trial_index,cache['stored_trial_index'])
    dt=float(np.diff(edges)[0]);centers=(edges[:-1]+edges[1:])/2
    absolute_edges=trials.goCue_start_time.to_numpy()[:,None]+edges
    with Recording(recording_cfg.recording) as rec:
        selected=rec.units[rec.units.id.astype(str).eq(str(reference_id))]
        if len(selected)!=1:
            raise ValueError('Expected one reference neuron')
        unit=selected.iloc[0]
        spikes=rec.spikes(int(unit.source_unit_row))-float(rec.info['origin_s'])
        spike_counts=np.diff(np.searchsorted(spikes,absolute_edges,side='left'),axis=1)
        expected=np.array([np.count_nonzero((spikes>=a)&(spikes<b)) for a,b in absolute_edges[:,[0,-1]]])
        np.testing.assert_array_equal(spike_counts.sum(1),expected)
        # Independently recheck the cached licking rows against the recording.
        contacts=np.sort(np.concatenate([rec.events(side+'_lick') for side in ['left','right']]))-float(rec.info['origin_s'])
        np.testing.assert_array_equal(lick_counts,np.diff(np.searchsorted(contacts,absolute_edges,side='left'),axis=1))
    render_paired_trials(output,trials,lick_counts,spike_counts,edges,unit.ccf_acronym,reference_id,
                         'cue',f'cue_lick_neuron_{reference_id}_paired',
                         'Same 523 usable choice trials as the preceding licking figure.')
    np.savez_compressed(output/f'cache/neuron_{reference_id}_cue_counts.npz',counts=spike_counts,edges_s=edges,stored_trial_index=trials.stored_trial_index.to_numpy())


def render_paired_trials(output,trials,lick_counts,spike_counts,edges,region,reference_id,alignment,stem,note):
    """Render matched lick/neuron arrays without changing their trial order."""
    dt=float(np.diff(edges)[0]);centers=(edges[:-1]+edges[1:])/2
    assert spike_counts.shape==lick_counts.shape
    lick_rates=lick_counts/dt;spike_rates=spike_counts/dt
    spike_cap=max(1,float(np.quantile(spike_counts,.995)))/dt
    fig=plt.figure(figsize=(16,13))
    grid=fig.add_gridspec(2,2,left=.065,right=.97,top=.87,bottom=.2,hspace=.38,wspace=.19)
    mean_limits=[max(lick_rates[trials.condition.eq(c)].mean(0).max() for c in CONDITIONS),
                 max(spike_rates[trials.condition.eq(c)].mean(0).max() for c in CONDITIONS)]
    row_map=[]
    for c,condition in enumerate(CONDITIONS):
        ids=np.flatnonzero(trials.condition.eq(condition))
        assert trials.iloc[ids].goCue_start_time.is_monotonic_increasing
        block=grid[c//2,c%2].subgridspec(2,2,height_ratios=[1,4],hspace=.12,wspace=.1)
        heat_axes=[]
        for col,(rates,name,color,cap) in enumerate([(lick_rates,'Licking · both spouts','#2878a1',2/dt),
                                                    (spike_rates,f'{region} neuron {reference_id}','#9b4c24',spike_cap)]):
            top=fig.add_subplot(block[0,col])
            ax=fig.add_subplot(block[1,col],sharex=top,sharey=heat_axes[0] if heat_axes else None)
            heat_axes.append(ax)
            top.plot(centers,rates[ids].mean(0),color=color,lw=1.3)
            top.set(title=name,ylim=(0,mean_limits[col]*1.12),ylabel='Licks/s' if col==0 else 'Spikes/s')
            top.tick_params(labelbottom=False,labelsize=8)
            im=ax.imshow(rates[ids],origin='lower',aspect='auto',interpolation='nearest',cmap='magma',
                         vmin=0,vmax=cap,extent=[edges[0],edges[-1],.5,len(ids)+.5])
            if col==0: lick_im=im
            else: spike_im=im
            ticks=np.unique(np.round(np.linspace(1,len(ids),4)).astype(int))
            ax.set(yticks=ticks,xticks=[-1,0,1,2,3],xlabel=f'Time from {alignment} (s)')
            if col==0: ax.set_ylabel('Trial · earliest at bottom')
            else: ax.tick_params(labelleft=False)
            for a in [top,ax]:
                a.axvline(0,color='#60c8c8',ls='--',lw=1)
                a.set_xlim(edges[0],edges[-1])
                a.spines[['top','right']].set_visible(False)
        position=grid[c//2,c%2].get_position(fig)
        fig.text((position.x0+position.x1)/2,position.y1+.04,
                 f'{condition.replace("_"," · ").upper()} · {len(ids)} matched trials',ha='center',fontsize=14)
        for rank,idx in enumerate(ids,1):
            row_map.append(dict(condition=condition,row_from_bottom=rank,stored_trial_index=int(trials.stored_trial_index.iloc[idx]),cue_time_s=trials.goCue_start_time.iloc[idx]))
        print(f'{condition}: {len(ids)} identical trial rows; {int(spike_counts[ids].sum())} spikes')
    fig.suptitle(f'December 10 · {alignment}-aligned licking and {region} neuron {reference_id}',fontsize=20,y=.98)
    fig.text(.5,.94,'Identical trials and time bins in each pair · 50-ms bins · no smoothing',ha='center',fontsize=12)
    fig.colorbar(lick_im,cax=fig.add_axes([.12,.125,.3,.013]),orientation='horizontal',label='Lick rate (licks/s)',extend='max')
    fig.colorbar(spike_im,cax=fig.add_axes([.59,.125,.3,.013]),orientation='horizontal',label='Neuron 598 firing rate (spikes/s)',extend='max')
    saturated=int((spike_rates>spike_cap).sum())
    fig.text(.065,.025,f'Each row is the same trial in both heatmaps; earliest at bottom. Dashed line = {alignment}.\n'
             'Upper traces: trial-averaged rates. Each signal uses one shared color scale across all four conditions; scales differ between signals.\n'
             f'Lick colors cap at 2 contacts/bin. Neural colors cap at the pooled 99.5th percentile ({spike_cap:g} spikes/s; {saturated} bins above cap).\n'
             f'Exact counts retained; mean curves are not clipped. {note}',fontsize=10)
    fig.savefig(output/f'{stem}.png',dpi=180);plt.close(fig)
    pd.DataFrame(row_map).to_csv(output/f'{stem}_trial_order.csv',index=False)
