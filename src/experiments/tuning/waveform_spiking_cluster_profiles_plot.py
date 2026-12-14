"""Profiles of the fixed candidate waveform/spiking groups."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {1: '#79619c', 2: '#36958c'}


def draw_features(frame, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    panels = [('trough_half_width_ms', 'Trough half-width (ms)', 1),
              ('trough_to_peak_ms', 'Trough-to-peak time (ms)', 1),
              ('precue_rate_hz', 'Pre-cue firing rate (Hz)', 1),
              ('isi_cv2', 'Spike irregularity (CV2)', 1),
              ('short_isi_fraction', 'Interspike intervals under 10 ms (%)', 100),
              ('precue_fano', 'Trial spike-count Fano factor', 1)]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6), layout='constrained')
    for ax, (name, title, scale) in zip(axes.flat, panels):
        for cluster, part in frame.groupby('cluster'):
            values = np.sort(part[name].to_numpy()*scale)
            ax.step(values, np.arange(1,len(values)+1)/len(values), where='post', color=COLORS[cluster], lw=2,
                    label=f'Group {cluster} (n={len(values)})')
            ax.plot(np.median(values), .5, 'o', color=COLORS[cluster], ms=5)
        ax.set(xlabel=title, ylabel='Cumulative fraction', ylim=(0, 1.02))
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    axes[0,0].legend(frameon=False, fontsize=9)
    fig.savefig(output/'cluster_feature_distributions.png', dpi=200)
    plt.close(fig)


def draw_composition(frame, output):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), layout='constrained')
    for ax, column, title in zip(axes.flat, ['animal','label','region','session','sorting'],
                                 ['Animal','Cell label','Region','Session','Sorting label']):
        counts = pd.crosstab(frame[column], frame.cluster).reindex(columns=[1,2], fill_value=0)
        fraction = counts.div(counts.sum(axis=1), axis=0)*100
        y = np.arange(len(counts))
        left = np.zeros(len(counts))
        for cluster in [1,2]:
            ax.barh(y, fraction[cluster], left=left, color=COLORS[cluster], height=.7, label=f'Group {cluster}')
            for pos, low, width, count in zip(y,left,fraction[cluster],counts[cluster]):
                if width>8:
                    ax.text(low+width/2,pos,str(count),color='white',ha='center',va='center',fontsize=9)
            left += fraction[cluster].to_numpy()
        labels = [str(v)[:10] if column=='session' else str(v) for v in counts.index]
        ax.set(yticks=y, yticklabels=labels, xlim=(0,100), xlabel='Percent of units', title=title)
        ax.invert_yaxis()
        if column=='session':
            ax.tick_params(axis='y',labelsize=8)
    axes[0,0].legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.08),ncol=2)
    ax = axes[1,2]
    for cluster,part in frame.groupby('cluster'):
        ax.scatter(part.membership_probability,part.omitted_assignment_agreement,
                   s=18,color=COLORS[cluster],alpha=.7,linewidths=0)
    ax.axhline(.9,ls=':',color='#aaaaaa',lw=1)
    ax.set(xlabel='Original mixture membership',ylabel='Assignment agreement when omitted',
           title='Unit assignment stability', xlim=(.48,1.02),ylim=(-.02,1.02))
    ax.grid(alpha=.12)
    fig.savefig(output/'cluster_composition_stability.png',dpi=200)
    plt.close(fig)


def draw_responses(frame, times, curves, output):
    fig, axes = plt.subplots(1, 2, figsize=(9,3.7),layout='constrained')
    for ax,delta,title in zip(axes,[False,True],['Go-cue aligned activity','Baseline-subtracted activity']):
        for cluster in [1,2]:
            mask=frame.cluster.eq(cluster).to_numpy()
            values=curves[mask].copy()
            if delta:
                values-=frame.loc[mask,'response_baseline_hz'].to_numpy()[:,None]
            low,median,high=np.quantile(values,[.25,.5,.75],axis=0)
            ax.fill_between(times,low,high,color=COLORS[cluster],alpha=.12)
            ax.plot(times,median,color=COLORS[cluster],lw=2,label=f'Group {cluster}')
        ax.axvline(0,color='#777777',ls='--',lw=1)
        if delta:
            ax.axhline(0,color='#aaaaaa',lw=.8)
        ax.set(xlabel='Time from go cue (s)',ylabel='Change in rate (Hz)' if delta else 'Firing rate (Hz)',
               title=title,xlim=(times[0],times[-1]))
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.15)
    axes[0].legend(frameon=False)
    fig.savefig(output/'cluster_cue_responses.png',dpi=200)
    plt.close(fig)
