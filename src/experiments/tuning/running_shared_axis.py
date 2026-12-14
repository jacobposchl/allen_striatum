"""Matched running onset/offset PSTHs ordered by an existing shared axis."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.experiments.tuning.movement_licking import running_bouts


def run(cfg):
    output=Path(cfg.output);(output/'cache').mkdir(parents=True,exist_ok=True)
    scores=pd.read_csv(cfg.axis_positions).sort_values(['axis_score','unit_id'],ascending=[False,True]).reset_index(drop=True)
    units=pd.read_csv(cfg.unit_source).set_index('id').loc[scores.unit_id].reset_index()
    np.testing.assert_array_equal(units.id,scores.unit_id)
    assert scores.axis_score.is_monotonic_decreasing
    dt=float(cfg.bin_size_s);smooth=int(cfg.smooth_bins);half=smooth//2
    offsets=-cfg.before_s+np.arange(round((cfg.before_s+cfg.after_s)/dt)+1)*dt
    edges=offsets[0]+(np.arange(len(offsets)+2*half+1)-half-.5)*dt
    with Recording(cfg.recording) as rec:
        origin=float(rec.info['origin_s'])
        times,velocity=rec.signal('speed',domain='behavior');times=times-origin
        speed=np.abs(velocity);native_dt=float(np.median(np.diff(times)))
        np.testing.assert_allclose(np.diff(times),native_dt,rtol=1e-6,atol=1e-8)
        bounds=rec.intervals('behavior')-origin
        valid=np.isfinite(speed)
        bouts,audit,smoothed=running_bouts(speed,valid,cfg.running,native_dt)
        # Detection helper uses a zero-origin grid; restore the actual recording timestamps.
        for frame in [bouts,audit]:
            frame['onset_s']=times[frame.start_bin.to_numpy()]
            frame['offset_s']=times[0]+frame.stop_bin.to_numpy()*native_dt
        full=[]
        for row in bouts.itertuples():
            good=True
            for t in [row.onset_s,row.offset_s]:
                support=(times>=t+edges[0])&(times<=t+edges[-1])
                good &= any(t+edges[0]>=a and t+edges[-1]<=b for a,b in bounds)
                good &= support.sum()>0 and valid[support].mean()>=cfg.running.min_bout_coverage
            full.append(good)
        bouts['complete_paired_windows']=full
        bouts=bouts[bouts.complete_paired_windows].reset_index(drop=True)
        assert len(bouts)>0 and np.all(bouts.offset_s>bouts.onset_s)
        midpoint=float((bounds[0,0]+bounds[-1,1])/2)
        bouts['session_half']=np.where(bouts.onset_s<midpoint,'First half','Second half')
        event_times=np.stack([bouts.onset_s.to_numpy(),bouts.offset_s.to_numpy()])
        firing=np.empty((2,len(bouts),len(units),len(offsets)),float)
        for u,row in enumerate(units.source_unit_row):
            spikes=rec.spikes(int(row))-origin
            counts=np.diff(np.searchsorted(spikes,event_times[:,:,None]+edges,side='left'),axis=-1)
            firing[:,:,u]=np.lib.stride_tricks.sliding_window_view(counts,smooth,axis=-1).mean(-1)/dt
        speed_curves=np.empty((2,len(bouts),len(offsets)))
        for e in range(2):
            for b in range(len(bouts)):
                for j,t in enumerate(event_times[e,b]+offsets):
                    lo,hi=np.searchsorted(times,[t-dt/2,t+dt/2])
                    speed_curves[e,b,j]=np.nanmean(speed[lo:hi])
        identity=rec.identity
    mean=firing.mean(1)
    # One scaling per neuron, shared across both events and session halves.
    center=mean.mean(axis=(0,2));scale=mean.std(axis=(0,2))
    means={};maps={};speeds={};sizes={}
    for label,mask in [('All bouts',np.ones(len(bouts),bool)),('First half',bouts.session_half.eq('First half').to_numpy()),('Second half',bouts.session_half.eq('Second half').to_numpy())]:
        if not mask.any(): continue
        means[label]=firing[:,mask].mean(1)
        maps[label]=np.divide(means[label]-center[None,:,None],scale[None,:,None],out=np.full_like(means[label],np.nan),where=scale[None,:,None]>1e-9)
        speeds[label]=speed_curves[:,mask].mean(1);sizes[label]=int(mask.sum())
    plot_responses(output,units,scores,offsets,maps,speeds,sizes,['All bouts'],'running_onset_offset_shared_axis.png')
    plot_responses(output,units,scores,offsets,maps,speeds,sizes,[k for k in ['First half','Second half'] if k in maps],'running_onset_offset_session_halves.png')
    plot_timeline(output,times,speed,bouts,bounds,midpoint,cfg)
    audit['used_for_paired_psth']=audit.bout_id.isin(bouts.bout_id)
    audit.to_csv(output/'bout_detection_audit.csv',index=False);bouts.to_csv(output/'running_bouts.csv',index=False)
    units['axis_score']=scores.axis_score.to_numpy();units['row_rank']=np.arange(1,len(units)+1)
    units.to_csv(output/'neuron_row_order.csv',index=False)
    np.savez_compressed(output/'cache/running_onset_offset.npz',firing_hz=firing,speed_cm_s=speed_curves,
                        event_times_s=event_times,offsets_s=offsets,pooled_center_hz=center,pooled_scale_hz=scale,
                        unit_id=units.id.to_numpy(),axis_score=scores.axis_score.to_numpy())
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings.update(source_identity=identity,midpoint_min=midpoint/60,bouts=len(bouts),normalization='One mean and SD per neuron across pooled onset and offset PSTHs; reused for both halves',
                    ordering='Saved equal-condition-weight neuron-mean cue-embedding axis score; fixed across running bouts and halves')
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    print(f'{len(bouts)} bouts; {len(units)} neurons; half boundary {midpoint/60:.2f} min')
    print(bouts.groupby('session_half').agg(bouts=('bout_id','size'),total_running_s=('duration_s','sum'),median_duration_s=('duration_s','median')).to_string())


def plot_responses(output,units,scores,offsets,maps,speeds,sizes,labels,filename):
    fig=plt.figure(figsize=(13,8 if len(labels)==1 else 13))
    grid=fig.add_gridspec(len(labels),2,left=.14,right=.86,top=.80 if len(labels)==1 else .86,bottom=.19 if len(labels)==1 else .14,hspace=.35,wspace=.4)
    names=['CP','ACB','D1','D2','Unlabeled'];colors=['#c99419','#334b62','#7b3294','#008837','#bdbdbd']
    cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
    for r,label in enumerate(labels):
        for e,event in enumerate(['onset','offset']):
            sub=grid[r,e].subgridspec(2,1,height_ratios=[1,5],hspace=.1)
            top=fig.add_subplot(sub[0]);ax=fig.add_subplot(sub[1],sharex=top)
            top.plot(offsets,speeds[label][e],color='#344c63')
            top.axvline(0,color='black',ls='--',lw=.7)
            top.set(ylabel='Speed\n(cm/s)',title=f'RUNNING {event.upper()} · {label.lower()}\n{sizes[label]} matched bouts')
            top.tick_params(labelbottom=False)
            im=ax.imshow(maps[label][e],aspect='auto',interpolation='nearest',cmap=cmap,vmin=-2.5,vmax=2.5,
                         extent=[offsets[0]-.025,offsets[-1]+.025,len(units),0])
            for x,column,labels_,palette in [(-.08,'ccf_acronym',names[:2],colors[:2]),(-.045,'label',names[2:],colors[2:])]:
                codes=units[column].map({name:i for i,name in enumerate(labels_)})
                assert codes.notna().all()
                strip=ax.inset_axes([x,0,.025,1]);strip.imshow(codes.to_numpy()[:,None],aspect='auto',interpolation='nearest',
                        cmap=ListedColormap(palette),vmin=-.5,vmax=len(labels_)-.5);strip.set_axis_off()
            ax.axvline(0,color='black',ls='--',lw=.8)
            ticks=np.array([0,len(units)//2,len(units)-1])
            ax.set(yticks=ticks+.5,yticklabels=ticks+1,xlim=(-1,1),xticks=[-1,-.5,0,.5,1],
                   xlabel=f'Time from running-bout {event} (s)',ylabel='Shared-axis rank · high → low')
            ax.tick_params(axis='y',pad=40,length=0)
    fig.suptitle(f'December 10 · running-bout onset and offset\n{len(units)} neurons ordered by the existing licking-derived shared axis',fontsize=17)
    fig.legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],loc='upper center',bbox_to_anchor=(.5,.92 if len(labels)==1 else .95),ncol=5,frameon=False)
    fig.colorbar(im,cax=fig.add_axes([.92,.3,.016,.4]),label='Firing rate · common within-neuron z-score',extend='both')
    fig.text(.08,.035,'Same bouts on left and right; equal bout weights. All behavioral contexts before optotagging; no trial-choice restriction.\n'
             'Fixed pooled neuron scores from cue embeddings; no refitting to running. CP/ACB single- and multi-units with existing scores.\n'
             '50-ms spike bins; 150-ms smoothing. One normalization per neuron across pooled onset + offset PSTHs, reused in every panel.\n'
             'Running: smoothed speed ≥1 cm/s to start, <0.5 cm/s to end; duration ≥2 s; gaps ≤1 s merged.',fontsize=9)
    fig.savefig(output/filename,dpi=180);plt.close(fig)


def plot_timeline(output,times,speed,bouts,bounds,midpoint,cfg):
    fig,axes=plt.subplots(2,1,figsize=(14,5),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    axes[0].plot(times[::10]/60,speed[::10],color='#536a7d',lw=.6)
    axes[0].axhline(cfg.running.onset_cm_s,color='gray',ls=':',lw=.8)
    for row in bouts.itertuples():
        color='#306b99' if row.session_half=='First half' else '#c66f2d'
        axes[0].axvspan(row.onset_s/60,row.offset_s/60,color=color,alpha=.25)
    axes[0].set(ylabel='Speed (cm/s)',title='Detected bouts shaded; dotted line = 1 cm/s onset threshold')
    bins=np.arange(0,np.ceil(bounds[-1,1]/300)*5+5,5)
    axes[1].hist(bouts.onset_s/60,bins=bins,color='#7299b5',edgecolor='white')
    axes[1].set(xlabel='Recording time (min)',ylabel='Bout count\nper 5 min',xlim=(0,bounds[-1,1]/60))
    for ax in axes:
        ax.axvline(midpoint/60,color='black',ls='--',lw=1)
        ax.spines[['top','right']].set_visible(False)
    first=int(bouts.session_half.eq('First half').sum());last=len(bouts)-first
    fig.suptitle(f'December 10 · {len(bouts)} running bouts: {first} in first half, {last} in second half',fontsize=16)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(output/'running_bouts_recording_timeline.png',dpi=180);plt.close(fig)
