"""Scientific figures for cue-excluded lick lag profiles and firing-rate changes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(output,units,full,local,lags,starts,stops,exposure,contacts,rate_all,rate_eligible,examples,cfg):
    centers=(starts+stops)/120
    extent=[centers[0]-cfg.step_s/120,centers[-1]+cfg.step_s/120,lags[0]-.025,lags[-1]+.025]
    cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#dddddd')
    with np.load(output/'cache/profiles.npz') as z:
        block_times=z['block_centers']/60; block_licks=z['block_licks']; block_exposure=z['block_exposure']
    fig,axes=plt.subplots(3,1,figsize=(13,7),sharex=True,layout='constrained')
    axes[0].bar(block_times,block_licks[:,1],width=.45,label='Left',color='#3178ad')
    axes[0].bar(block_times,-block_licks[:,2],width=.45,label='Right (plotted downward)',color='#d78334')
    axes[0].set_ylabel('Eligible lick contacts\nper 30 s'); axes[0].legend(fontsize=9)
    axes[1].bar(block_times,block_exposure,width=.45,color='#6e8c91')
    axes[1].set_ylabel('Eligible seconds\nper 30 s')
    axes[2].plot(centers,contacts[0],'o-',label='Both spouts',color='#654b91')
    axes[2].plot(centers,contacts[1],'o-',label='Left',color='#3178ad')
    axes[2].plot(centers,contacts[2],'o-',label='Right',color='#d78334')
    axes[2].set(xlabel='Recording time (min)',ylabel='Contacts in each\n10-minute window',xlim=(0,76))
    axes[2].legend(fontsize=9)
    for ax in axes:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · licking outside every cue ±3 s\nFull ±1 s lag and 150 ms smoothing support also excluded',fontsize=14)
    fig.savefig(output/'eligible_lick_timing.png',dpi=180);plt.close(fig)

    strength=np.max(np.nan_to_num(abs(full[1,0]),nan=-1),axis=-1)
    chosen=np.argsort(np.nan_to_num(strength,nan=-1))[-60:]
    peak=np.argmax(np.nan_to_num(abs(full[1,0,chosen]),nan=-1),axis=-1)
    chosen=chosen[np.argsort(peak,kind='stable')]
    fig,axes=plt.subplots(1,3,figsize=(14,9),layout='constrained')
    vmax=max(.15,float(np.nanquantile(abs(full[:,0,chosen]),.99)))
    for mode,ax in enumerate(axes[:2]):
        im=ax.imshow(full[mode,0,chosen],aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax,
                     extent=[lags[0]-.025,lags[-1]+.025,len(chosen),0],interpolation='nearest')
        ax.axvline(0,color='black',lw=.6)
        ax.set(xlabel='Lag (s): negative = neural lead',title=['Raw rate correlation','After removing 30-s block means'][mode])
    axes[0].set_ylabel('60 strongest units, ordered by adjusted peak lag\nSame neuron order in all panels')
    values=np.log1p(rate_all[:,chosen].T)
    values=(values-values.mean(1,keepdims=True))/np.maximum(values.std(1,keepdims=True),1e-8)
    ri=axes[2].imshow(values,aspect='auto',cmap='PiYG',vmin=-2,vmax=2,
                      extent=[extent[0],extent[1],len(chosen),0],interpolation='nearest')
    axes[2].set(xlabel='Recording time (min)',title='Firing-rate changes\nAll behavior; per-neuron log-rate z score')
    fig.colorbar(im,ax=axes[:2],shrink=.5,label='Pearson r')
    fig.colorbar(ri,ax=axes[2],shrink=.5,label='Within-neuron z score')
    fig.suptitle('Lick association and firing-rate changes · CP/ACB SUA + MUA\nExploratory strongest-unit selection; correlations use cue-excluded data',fontsize=14)
    fig.savefig(output/'population_lag_and_rate.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(len(examples),3,figsize=(16,2.8*len(examples)),squeeze=False)
    for row,unit in enumerate(examples):
        values=local[:,0,:,unit]
        limit=max(.12,float(np.nanmax(abs(values)))) if np.isfinite(values).any() else .12
        for mode in range(2):
            ax=axes[row,mode]
            im=ax.imshow(values[mode].T,origin='lower',aspect='auto',extent=extent,cmap=cmap,
                         vmin=-limit,vmax=limit,interpolation='nearest')
            ax.axhline(0,color='black',lw=.7)
            for w,curve in enumerate(values[mode]):
                if np.isfinite(curve).any():
                    peak=int(np.nanargmax(abs(curve)))
                    if abs(curve[peak])>=cfg.display_minimum_abs_r:
                        ax.scatter(centers[w],lags[peak],s=15,facecolor='none',edgecolor='black',lw=.8)
            ax.set_ylabel('Lag (s)')
            fig.colorbar(im,ax=ax,pad=.02,fraction=.045,label='r')
        metadata=units.iloc[unit]
        axes[row,0].set_title(f'Unit {metadata.id} · {metadata.ccf_acronym} · {metadata.decoder_label}\nRaw lag profile',fontsize=10)
        axes[row,1].set_title('30-second block means removed\nCircles: largest |r|, if ≥0.1',fontsize=10)
        ax=axes[row,2]
        ax.plot(centers,rate_all[:,unit],'o-',color='#444444',label='All behavior',markersize=3)
        ax.plot(centers,rate_eligible[:,unit],'o-',color='#bd7224',label='Cue-excluded lag anchors',markersize=3)
        ax.set(ylabel='Mean firing rate (Hz)',title='Same neuron: slow rate changes',xlim=(extent[0],extent[1]))
        ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
        if row==0:ax.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Recording time (min)')
    fig.suptitle('Does the lick-related lag profile change over time?\nFirst three: strongest overall; last three: selected for changing local peaks',fontsize=15,y=.998)
    fig.text(.5,.005,'10-minute windows every 5 min overlap. Gray = low contact/exposure support or constant firing. Peaks at ±1 s hit the search boundary.\n150-ms centered smoothing limits timing precision; selected examples are descriptive, not evidence of smooth biological drift.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.96))
    fig.savefig(output/'individual_lag_profiles_over_time.png',dpi=180);plt.close(fig)
