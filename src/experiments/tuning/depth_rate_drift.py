"""Anatomically ordered rates and descriptive timing of local population changes."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import read_trials, selected_units


def rate_changes(z, flank):
    """Difference of adjacent nonoverlapping flank means at each candidate boundary."""
    n=z.shape[1]
    prefix=np.pad(np.cumsum(np.nan_to_num(z),axis=1),((0,0),(1,0)))
    counts=np.pad(np.cumsum(np.isfinite(z),axis=1),((0,0),(1,0)))
    index=np.arange(flank,n-flank+1)
    left=(prefix[:,index]-prefix[:,index-flank])/flank
    right=(prefix[:,index+flank]-prefix[:,index])/flank
    complete=(counts[:,index+flank]-counts[:,index-flank])==2*flank
    change=np.full(z.shape,np.nan)
    change[:,index]=np.where(complete,right-left,np.nan)
    return change


def behavior_adjustment(z, lick_rates, speed, bands, n_bands):
    """Descriptive same-bin linear adjustment; retains original per-neuron scale."""
    x=np.column_stack([np.ones(len(speed)),np.log1p(lick_rates.T),np.log1p(speed)])
    residual=np.full_like(z,np.nan);explained=np.full(len(z),np.nan)
    for unit in range(len(z)):
        valid=np.isfinite(z[unit])&np.isfinite(x).all(1)
        if valid.sum()<10:continue
        beta=np.linalg.lstsq(x[valid],z[unit,valid],rcond=None)[0]
        residual[unit,valid]=z[unit,valid]-x[valid]@beta
        variance=np.var(z[unit,valid])
        explained[unit]=1-np.var(residual[unit,valid])/variance if variance>0 else np.nan
    depth_residual=np.full((n_bands,z.shape[1]),np.nan)
    for band in range(n_bands):
        values=residual[bands==band];n=np.isfinite(values).sum(0)
        depth_residual[band]=np.divide(np.nansum(values,axis=0),n,out=np.full(z.shape[1],np.nan),where=n>0)
    return depth_residual,explained


def run(cfg):
    require_compute()
    output=Path(cfg.output)
    if output.exists():raise FileExistsError(output)
    dt,width=float(cfg.fine_bin_s),float(cfg.display_bin_s)
    factor=int(round(width/dt))
    if not np.isclose(factor*dt,width):raise ValueError('Display bin must be divisible by fine bin')
    with Recording(cfg.recording) as recording:
        origin=float(recording.info['origin_s']); bounds=recording.intervals('behavior')-origin
        _,units=selected_units(recording,cfg.regions,cfg.sorting)
        if units.ccf_dv.isna().any():raise ValueError('Missing anatomical dorsoventral coordinate')
        units=units.sort_values(['ccf_dv','source_unit_row']).reset_index(drop=True)
        nb=int(np.ceil(bounds[-1,1]/width));edges=np.arange(nb*factor+1)*dt
        times=(edges[:-1]+edges[1:])/2
        behavior=np.zeros(len(times),bool)
        for a,b in bounds:behavior|=(edges[:-1]>=a)&(edges[1:]<=b)
        outside=behavior.copy()
        cues=read_trials(recording,origin).goCue_start_time.dropna().to_numpy()
        for cue in cues:outside&=(edges[1:]<=cue-cfg.cue_exclusion_s)|(edges[:-1]>=cue+cfg.cue_exclusion_s)
        masks=np.array([behavior,outside])
        exposure=masks.reshape(2,nb,factor).sum(-1)*dt
        counts=np.empty((2,len(units),nb),np.int64)
        for j,unit in enumerate(units.source_unit_row):
            fine=np.diff(np.searchsorted(recording.spikes(int(unit))-origin,edges,side='left'))
            counts[:,j]=(fine[None]*masks).reshape(2,nb,factor).sum(-1)
        licks=np.array([np.histogram(recording.events(side+'_lick')-origin,edges)[0]
                       for side in ['left','right']])
        lick_rates=np.divide((licks*behavior).reshape(2,nb,factor).sum(-1),exposure[0],
                             out=np.full((2,nb),np.nan),where=exposure[0]>0)
        st,sv=recording.signal('speed',domain='behavior');st-=origin;sv=np.asarray(sv).ravel()
        valid=np.isfinite(st)&np.isfinite(sv)&(st>=0)&(st<nb*width)
        si=(st[valid]/width).astype(int);sn=np.bincount(si,minlength=nb)
        speed=np.divide(np.bincount(si,weights=abs(sv[valid]),minlength=nb),sn,
                        out=np.full(nb,np.nan),where=sn>0)
        source_identity=recording.identity
    rates=np.divide(counts,exposure[:,None],out=np.full(counts.shape,np.nan),
                    where=exposure[:,None]>=cfg.minimum_exposure_s)
    log=np.log1p(rates)
    mean=np.nanmean(log[0],axis=1,keepdims=True);sd=np.nanstd(log[0],axis=1,keepdims=True)
    z=np.divide(log-mean[None],sd[None],out=np.full_like(log,np.nan),where=sd[None]>1e-8)
    mean_rate=counts[0].sum(1)/exposure[0].sum()
    units['behavior_mean_rate_hz']=mean_rate
    units['log_rate_sd']=sd[:,0]
    boundaries=np.arange(nb+1)*width
    centers=(boundaries[:-1]+boundaries[1:])/2
    change=rate_changes(z[0],int(round(cfg.change_flank_s/width)))
    periods=[('whole',0,bounds[-1,1]),('early',0,1500),('middle',1500,3000),('late',3000,bounds[-1,1])]
    records=[]
    for label,a,b in periods:
        ids=np.flatnonzero((boundaries[:-1]>=a)&(boundaries[:-1]<b))
        for u in range(len(units)):
            c=change[u,ids]
            if not np.isfinite(c).any():continue
            for direction,sign in [('increase',1),('decrease',-1)]:
                best=ids[np.nanargmax(sign*c)]
                amplitude=sign*change[u,best]
                records.append(dict(unit_index=u,unit_id=units.id.iloc[u],region=units.ccf_acronym.iloc[u],
                                    sorting=units.decoder_label.iloc[u],dv_mm=units.ccf_dv.iloc[u]/1000,
                                    period=label,direction=direction,time_min=boundaries[best]/60,
                                    change_z=amplitude,mean_rate_hz=mean_rate[u],
                                    displayed=bool(amplitude>=cfg.change_minimum_z and mean_rate[u]>=cfg.change_minimum_mean_rate_hz)))
    changes=pd.DataFrame(records)
    associations=[]
    for (period,direction),frame in changes.groupby(['period','direction']):
        for region in ['all','CP','ACB']:
            for sorting in ['all','sua','mua']:
                subset=frame.loc[frame.displayed & ((frame.region==region)|(region=='all'))
                                 &((frame.sorting==sorting)|(sorting=='all'))]
                if len(subset)>=5 and subset.time_min.nunique()>1 and subset.dv_mm.nunique()>1:
                    rho=float(spearmanr(subset.dv_mm,subset.time_min).statistic)
                else:rho=np.nan
                associations.append(dict(period=period,direction=direction,region=region,sorting=sorting,
                                         units=len(subset),depth_time_spearman=rho))
    depth_edges=np.arange(np.floor(units.ccf_dv.min()/cfg.depth_bin_um)*cfg.depth_bin_um,
                          units.ccf_dv.max()+cfg.depth_bin_um,cfg.depth_bin_um)
    bands=np.digitize(units.ccf_dv,depth_edges)-1
    depth_z=np.full((len(depth_edges)-1,nb),np.nan)
    band_units=[]
    for band in range(len(depth_z)):
        m=bands==band;band_units.append(int(m.sum()))
        if m.any():
            data=z[0,m];n=np.isfinite(data).sum(0)
            depth_z[band]=np.divide(np.nansum(data,axis=0),n,out=np.full(nb,np.nan),where=n>0)
    depth_residual,explained=behavior_adjustment(z[0],lick_rates,speed,bands,len(depth_z))
    units['behavior_fit_in_sample_r2']=explained
    stability=[]
    whole=changes.loc[changes.period.eq('whole')].groupby('unit_index').change_z.max().reindex(np.arange(len(units)))
    for field in ['drift_ptp','drift_std','amplitude_cv_median','presence_ratio']:
        if field not in units:continue
        values=pd.to_numeric(units[field],errors='coerce').to_numpy();ok=np.isfinite(values)&np.isfinite(whole)
        rho=float(spearmanr(values[ok],whole[ok]).statistic) if ok.sum()>=5 else np.nan
        stability.append(dict(metric=field,available_units=int(ok.sum()),change_magnitude_spearman=rho))
    output.mkdir(parents=True);(output/'cache').mkdir()
    units.to_csv(output/'units_depth_order.csv',index=False)
    changes.to_csv(output/'change_timing.csv',index=False)
    pd.DataFrame(associations).to_csv(output/'depth_timing_associations.csv',index=False)
    pd.DataFrame(stability).to_csv(output/'stability_associations.csv',index=False)
    pd.DataFrame(dict(time_min=centers/60,behavior_exposure_s=exposure[0],cue_excluded_exposure_s=exposure[1],
                      left_lick_hz=lick_rates[0],right_lick_hz=lick_rates[1],mean_abs_speed_cm_s=speed)).to_csv(output/'behavior_and_exposure.csv',index=False)
    np.savez_compressed(output/'cache/depth_rates.npz',rates=rates,z=z,counts=counts,exposure=exposure,
                        edges=boundaries,centers=centers,change=change,depth_edges=depth_edges,depth_z=depth_z,
                        band_units=band_units,lick_rates=lick_rates,speed=speed,depth_residual=depth_residual)
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings.update(source_identity=source_identity,units=len(units),behavior_bounds_s=bounds.tolist(),
                    ordering='Increasing anatomical ccf_dv; shallow to deep. Probe depth runs in the opposite direction for this recording.',
                    normalization='log(1+Hz), centered/scaled per unit using all-behavior 10-second bins; same normalization for cue-excluded panel',
                    change='Following 120-second mean minus preceding 120-second mean of normalized log-rate; only complete flanks; boundaries scored every 10 s',
                    interpretation='Descriptive selected change times; no significance claim or wave-speed inference. Spatial gradients can reflect regional differences or common state changes.',
                    stability='Only recording-wide unit summaries and averaged waveforms available through canonical data; no time-resolved amplitudes/waveforms/motion trace.')
    settings['behavior_adjustment']='Per-unit least squares on intercept, log(1+left lick rate), log(1+right lick rate), log(1+mean absolute speed) in the same 10-second bin; in-sample descriptive adjustment, not causal or exhaustive.'
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    from src.experiments.tuning.depth_rate_drift_plot import plot
    plot(output,units,rates,z,boundaries,depth_edges,depth_z,band_units,changes,lick_rates,speed,cfg,depth_residual)
    print(pd.DataFrame(associations).query("sorting=='all' and period=='whole'").round(3).to_string(index=False),flush=True)
    print(pd.DataFrame(stability).round(3).to_string(index=False),flush=True)
    print('Saved '+str(output),flush=True)
