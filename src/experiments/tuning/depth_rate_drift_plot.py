"""Depth-ordered firing plots with physical-depth aggregation and timing checks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(output,units,rates,z,edges,depth_edges,depth_z,band_units,changes,lick_rates,speed,cfg,depth_residual):
    time=edges/60;centers=(time[:-1]+time[1:])/2
    dv=units.ccf_dv.to_numpy()/1000
    ticks=np.linspace(dv.min(),dv.max(),7)
    positions=[np.argmin(abs(dv-d))+.5 for d in ticks]
    region_boundary=np.flatnonzero(units.ccf_acronym.to_numpy()[1:]!=units.ccf_acronym.to_numpy()[:-1])+1
    anatomical_boundaries=[(dv[b-1]+dv[b])/2 for b in region_boundary]
    cmap=plt.get_cmap('PiYG').copy();cmap.set_bad('#dddddd')
    rawmap=plt.get_cmap('viridis').copy();rawmap.set_bad('#dddddd')
    fig,axes=plt.subplots(4,1,figsize=(15,14),sharex=True,gridspec_kw={'height_ratios':[3,3,3,1.2]},layout='constrained')
    for ax,values,title in zip(axes[:3],[np.log1p(rates[0]),z[0],z[1]],
                                ['Absolute firing · all behavior','Relative activity · all behavior','Relative activity · cue ±3 s removed']):
        raw=title.startswith('Absolute')
        im=ax.pcolormesh(time,np.arange(len(units)+1),values,cmap=rawmap if raw else cmap,
                         vmin=0 if raw else -2,vmax=np.log1p(50) if raw else 2,shading='flat',rasterized=True)
        ax.set_ylim(len(units),0);ax.set_yticks(positions,[f'{v:.2f}' for v in dv[np.array(positions,dtype=int)]])
        ax.set_ylabel('Anatomical DV (mm)\nUnits ordered shallow → deep')
        ax.set_title(title,loc='left',fontsize=12)
        for boundary in region_boundary:
            ax.axhline(boundary,color='#151515',lw=.8,ls='--')
        split=region_boundary[0] if len(region_boundary) else len(units)
        ax.text(.995,1-(split/2)/len(units),'CP',transform=ax.transAxes,ha='right',va='center',bbox=dict(fc='white',alpha=.8,ec='none'),fontsize=9)
        ax.text(.995,1-((split+len(units))/2)/len(units),'ACB',transform=ax.transAxes,ha='right',va='center',bbox=dict(fc='white',alpha=.8,ec='none'),fontsize=9)
        cb=fig.colorbar(im,ax=ax,pad=.01,fraction=.025,label='Hz (log color scale)' if raw else 'Per-unit log-rate z score',extend='max' if raw else 'both')
        if raw:
            cb.set_ticks(np.log1p([0,1,5,10,25,50]),labels=['0','1','5','10','25','50'])
    axes[3].plot(centers,lick_rates[0],color='#2c79ac',lw=.9,label='Left licks')
    axes[3].plot(centers,lick_rates[1],color='#d57b2a',lw=.9,label='Right licks')
    axes[3].set(ylabel='Licks/s',xlabel='Recording time (min)',xlim=(0,time[-1]))
    twin=axes[3].twinx();twin.plot(centers,speed,color='#555555',lw=.9,alpha=.75,label='Speed')
    twin.set_ylabel('Mean |speed| (cm/s)');axes[3].legend(loc='upper left',fontsize=8);twin.legend(loc='upper right',fontsize=8)
    fig.suptitle('December 10 · all 318 CP/ACB units in anatomical order\nNonoverlapping 10-second bins; same neuron order in all panels',fontsize=16)
    fig.savefig(output/'all_units_anatomical_order.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(14,11),gridspec_kw={'height_ratios':[2.5,1.5,1.5]},layout='constrained')
    im=axes[0].pcolormesh(time,depth_edges/1000,depth_z,cmap=cmap,vmin=-1.2,vmax=1.2,shading='flat')
    axes[0].invert_yaxis();axes[0].set(xlabel='Recording time (min)',ylabel='Anatomical DV (mm)',title='Mean normalized activity in physical 200-µm depth bands')
    for boundary in anatomical_boundaries:axes[0].axhline(boundary,color='black',lw=.8,ls='--')
    counts_axis=axes[0].twinx();counts_axis.set_ylim(axes[0].get_ylim())
    counts_axis.set_yticks((depth_edges[:-1]+depth_edges[1:])/2000,band_units,fontsize=8)
    counts_axis.set_ylabel('Units per band')
    fig.colorbar(im,ax=axes[0],label='Mean per-unit log-rate z score',extend='both',fraction=.025)
    for ax,direction in zip(axes[1:],['increase','decrease']):
        frame=changes.loc[changes.period.eq('whole')&changes.direction.eq(direction)&changes.displayed]
        for region,color in [('CP','#367b9a'),('ACB','#bc7433')]:
            for sorting,marker in [('sua','o'),('mua','x')]:
                part=frame.loc[frame.region.eq(region)&frame.sorting.eq(sorting)]
                ax.scatter(part.time_min,part.dv_mm,s=22,c=color,marker=marker,alpha=.65,label=f'{region} {sorting.upper()} (n={len(part)})')
        ax.set(xlim=(0,time[-1]),ylim=(depth_edges[-1]/1000,depth_edges[0]/1000),xlabel='Time of strongest change (min)',ylabel='Anatomical DV (mm)',title=f'Largest sustained rate {direction} per unit')
        for boundary in anatomical_boundaries:ax.axhline(boundary,color='black',lw=.7,ls='--')
        ax.grid(alpha=.15);ax.legend(ncol=2,fontsize=8,loc='upper left')
    fig.suptitle('Does activity change progressively along depth?\nLower panels compare the next 2 minutes with the previous 2 minutes',fontsize=15)
    fig.savefig(output/'depth_bands_and_change_times.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(14,9),sharex=True,gridspec_kw={'height_ratios':[2.5,2.5,1]},layout='constrained')
    for ax,values,title in zip(axes[:2],[depth_z,depth_residual],['Observed activity','After same-bin licking and speed adjustment']):
        im=ax.pcolormesh(time,depth_edges/1000,values,cmap=cmap,vmin=-1.2,vmax=1.2,shading='flat')
        ax.invert_yaxis();ax.set(ylabel='Anatomical DV (mm)',title=title)
        for boundary in anatomical_boundaries:ax.axhline(boundary,color='black',lw=.7,ls='--')
        fig.colorbar(im,ax=ax,label='Mean normalized log-rate',fraction=.025,extend='both')
    axes[2].plot(centers,lick_rates[0],color='#2c79ac',lw=.9,label='Left licks')
    axes[2].plot(centers,lick_rates[1],color='#d57b2a',lw=.9,label='Right licks')
    axes[2].set(xlabel='Recording time (min)',ylabel='Licks/s',xlim=(0,time[-1]))
    twin=axes[2].twinx();twin.plot(centers,speed,color='#555555',lw=.9,label='Speed');twin.set_ylabel('|speed| (cm/s)')
    axes[2].legend(loc='upper left',fontsize=8);twin.legend(loc='upper right',fontsize=8)
    fig.suptitle('How much of the shared pattern follows measured behavior?\n200-µm bands · fixed normalization · descriptive linear adjustment, not a causal test',fontsize=14)
    fig.savefig(output/'depth_activity_behavior_adjustment.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    change=changes.loc[changes.period.eq('whole')].groupby('unit_index').change_z.max().reindex(np.arange(len(units))).to_numpy()
    for ax,field,label in zip(axes,['drift_ptp','amplitude_cv_median','presence_ratio'],
                              ['Stored drift peak-to-peak (µm)','Stored amplitude CV','Stored presence ratio']):
        values=units[field].to_numpy(float);ok=np.isfinite(values)&np.isfinite(change)
        for region,color in [('CP','#367b9a'),('ACB','#bc7433')]:
            m=ok&units.ccf_acronym.eq(region).to_numpy()
            ax.scatter(values[m],change[m],s=20,c=color,alpha=.7,label=region)
        if field=='drift_ptp':ax.set_xscale('symlog',linthresh=10)
        ax.set(xlabel=label,ylabel='Largest sustained |rate change| (z)',title=f'{ok.sum()}/{len(units)} units with both values')
        ax.grid(alpha=.15)
    axes[0].legend()
    fig.suptitle('Recording-wide stability summaries · these cannot locate motion in time',fontsize=14)
    fig.savefig(output/'recording_stability_comparison.png',dpi=180);plt.close(fig)
