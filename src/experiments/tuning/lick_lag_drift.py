"""Local lag profiles with full cue-mask support and within-block rate adjustment."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.data.recording import Recording
from src.data.task import read_trials, selected_units
from src.experiments.tuning.movement_licking import moving_average
from src.experiments.tuning.running_correlation import bin_count, common_lag_mask


def correlation_from_moments(n, sx, sy, sxx, syy, sxy):
    """Return ordinary correlation and correlation after centering each time block."""
    n = n[:, None, None]
    safe = np.maximum(n, 1)
    vx, vy, cov = sxx-sx*sx/safe, syy-sy*sy/safe, sxy-sx*sy/safe
    total = max(n.sum(), 1)
    raw_x = sxx.sum(0)-sx.sum(0)**2/total
    raw_y = syy.sum(0)-sy.sum(0)**2/total
    raw_cov = sxy.sum(0)-sx.sum(0)*sy.sum(0)/total
    values = []
    for xx, yy, xy in [(raw_x, raw_y, raw_cov), (vx.sum(0), vy.sum(0), cov.sum(0))]:
        denominator = np.sqrt(np.maximum(xx, 0)*np.maximum(yy, 0))
        values.append(np.divide(xy, denominator, out=np.full_like(xy, np.nan), where=denominator>1e-9))
    return np.clip(np.asarray(values), -1, 1)


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if output.exists():
        raise FileExistsError(output)
    dt = float(cfg.bin_size_s)
    half = int(cfg.smooth_bins)//2
    lag_bins = np.arange(-bin_count(cfg.maximum_lag_s, dt, 'maximum lag'),
                         bin_count(cfg.maximum_lag_s, dt, 'maximum lag')+1)
    lags = lag_bins*dt
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior')-origin
        _, units = selected_units(recording, cfg.regions, cfg.sorting)
        trials = read_trials(recording, origin)
        cues = trials.goCue_start_time.dropna().to_numpy()
        edges = np.arange(0, bounds[-1, 1], dt)
        times = (edges[:-1]+edges[1:])/2
        behavior = np.zeros(len(times), bool)
        for a, b in bounds:
            behavior |= (edges[:-1]>=a)&(edges[1:]<=b)
        valid = behavior.copy()
        for cue in cues:
            valid &= (edges[1:]<=cue-cfg.cue_exclusion_s)|(edges[:-1]>=cue+cfg.cue_exclusion_s)
        common = common_lag_mask(valid, [lag_bins.min()-half, lag_bins.max()+half])
        spikes = np.empty((len(units), len(times)), np.float32)
        for j, row in enumerate(units.source_unit_row):
            spikes[j] = np.diff(np.searchsorted(recording.spikes(int(row))-origin, edges))/dt
        lick_events = [recording.events(side+'_lick')-origin for side in ['left', 'right']]
        lick_counts = np.array([np.histogram(events, edges)[0] for events in lick_events])
        source_identity = recording.identity
    event_table = pd.DataFrame({'time_s':np.concatenate(lick_events),
                                'side':np.repeat(['left','right'],[len(v) for v in lick_events])}).sort_values('time_s').reset_index(drop=True)
    event_table['bout_id'] = (event_table.time_s.diff().fillna(np.inf)>cfg.bout_gap_s).cumsum()-1
    event_table['onset'] = ~event_table.bout_id.duplicated()
    event_table['offset'] = ~event_table.bout_id.duplicated(keep='last')
    event_table['bout_contacts'] = event_table.groupby('bout_id').time_s.transform('size')
    event_bins = np.searchsorted(edges,event_table.time_s.to_numpy(),side='right')-1
    inside = (event_bins>=0)&(event_bins<len(times))
    event_bins = np.clip(event_bins,0,len(times)-1)
    event_table['full_lag_support'] = inside & common[event_bins]
    event_table = event_table.loc[inside & valid[event_bins]].copy()
    lick_counts = np.vstack([lick_counts.sum(0), lick_counts])
    names = ['both', 'left', 'right']
    y = moving_average(spikes, cfg.smooth_bins)
    x = moving_average(lick_counts/dt, cfg.smooth_bins)
    block = np.floor(times/cfg.nuisance_block_s).astype(int)
    block_centers = (np.arange(block.max()+1)+.5)*cfg.nuisance_block_s
    anchors = [np.flatnonzero(common & (block==b)) for b in range(len(block_centers))]
    n = np.array([len(a) for a in anchors])
    starts = np.arange(0, times[-1]-cfg.window_s+dt, cfg.step_s)
    stops = starts+cfg.window_s
    windows = [np.flatnonzero((block_centers>=a)&(block_centers<b)) for a,b in zip(starts,stops)]
    if not np.allclose(starts/cfg.nuisance_block_s, np.round(starts/cfg.nuisance_block_s)) or not np.allclose(stops/cfg.nuisance_block_s, np.round(stops/cfg.nuisance_block_s)):
        raise ValueError('Analysis windows must align with nuisance blocks')
    full = np.full((2, 3, len(units), len(lags)), np.nan)
    local = np.full((2, 3, len(windows), len(units), len(lags)), np.nan)
    print(f'Binned {len(units)} units; {valid.sum()*dt:.2f} s outside cues, {common.sum()*dt:.2f} s common lag support', flush=True)
    for k, lag in enumerate(lag_bins):
        sx = np.zeros((len(anchors),3,1)); sy = np.zeros((len(anchors),1,len(units)))
        sxx, syy = np.zeros_like(sx), np.zeros_like(sy)
        sxy = np.zeros((len(anchors),3,len(units)))
        for b, ids in enumerate(anchors):
            if not len(ids):
                continue
            xx, yy = x[:, ids], y[:, ids+lag]
            sx[b,:,0], sy[b,0] = xx.sum(1), yy.sum(1)
            sxx[b,:,0], syy[b,0] = (xx*xx).sum(1), (yy*yy).sum(1)
            sxy[b] = xx@yy.T
        full[...,k] = correlation_from_moments(n,sx,sy,sxx,syy,sxy)
        for w, ids in enumerate(windows):
            local[:,:,w,:,k] = correlation_from_moments(n[ids],sx[ids],sy[ids],sxx[ids],syy[ids],sxy[ids])
    exposure, contacts, rate_all, rate_eligible, exposure_rows = [], [], [], [], []
    for w,(a,b) in enumerate(zip(starts,stops)):
        mask = common & (times>=a)&(times<b)
        all_mask = behavior & (times>=a)&(times<b)
        exposure.append(mask.sum()*dt)
        contacts.append(lick_counts[:,mask].sum(1))
        rate_all.append(spikes[:,all_mask].mean(1))
        rate_eligible.append(spikes[:,mask].mean(1))
        exposure_rows.append(dict(start_min=a/60, stop_min=b/60, center_min=(a+b)/120,
                                  exposure_s=exposure[-1], left_licks=contacts[-1][1], right_licks=contacts[-1][2]))
    exposure, contacts = np.asarray(exposure), np.asarray(contacts).T
    rate_all, rate_eligible = np.asarray(rate_all), np.asarray(rate_eligible)
    supported = (exposure[None]>=cfg.minimum_exposure_s)&(contacts>=cfg.minimum_licks)
    local = np.where(supported[None,:,:,None,None], local, np.nan)
    output.mkdir(parents=True)
    (output/'cache').mkdir()
    units.to_csv(output/'units.csv',index=False)
    event_table.to_csv(output/'eligible_licks.csv',index=False)
    pd.DataFrame(exposure_rows).to_csv(output/'window_support.csv',index=False)
    summary, trace = [], []
    for side,name in enumerate(names):
        for unit in range(len(units)):
            row = dict(unit_index=unit, unit_id=str(units.id.iloc[unit]), region=units.ccf_acronym.iloc[unit], side=name)
            for mode,label in enumerate(['raw','block_centered']):
                profile=full[mode,side,unit]
                if not np.isfinite(profile).any():
                    continue
                peak=int(np.nanargmax(abs(profile)))
                row[label+'_peak_r'],row[label+'_peak_lag_s']=profile[peak],lags[peak]
                for w in range(len(windows)):
                    curve=local[mode,side,w,unit]
                    if not np.isfinite(curve).any():
                        continue
                    best=int(np.nanargmax(abs(curve)))
                    trace.append(dict(unit_index=unit,side=name,mode=label,center_min=(starts[w]+stops[w])/120,
                                      peak_lag_s=lags[best],peak_r=curve[best],boundary_peak=bool(best in [0,len(lags)-1]),
                                      eligible_rate_hz=rate_eligible[w,unit],behavior_rate_hz=rate_all[w,unit],
                                      contacts=int(contacts[side,w]),exposure_s=exposure[w]))
            summary.append(row)
    pd.DataFrame(summary).to_csv(output/'unit_summary.csv',index=False)
    trace=pd.DataFrame(trace)
    trace.to_csv(output/'local_profiles.csv',index=False)
    # Strong examples and changing examples are explicitly selected on these data.
    strength=np.max(np.nan_to_num(abs(full[1,0]),nan=-1),axis=-1)
    ranked=np.argsort(np.nan_to_num(strength,nan=-1))[::-1]
    examples=list(ranked[:3]); changes=[]
    for unit in ranked[:60]:
        part=trace.loc[(trace.unit_index==unit)&trace.side.eq('both')&trace['mode'].eq('block_centered')
                       &(trace.peak_r.abs()>=cfg.display_minimum_abs_r)]
        if len(part)<4:continue
        spread=float(part.peak_lag_s.quantile(.9)-part.peak_lag_s.quantile(.1))
        changes.append((spread*float(part.peak_r.abs().median()),int(unit)))
    for _,unit in sorted(changes,reverse=True):
        if unit not in examples:examples.append(unit)
        if len(examples)==6:break
    example_table=units.iloc[examples][['id','source_unit_row','ccf_acronym','decoder_label','label']].copy()
    example_table.insert(0,'unit_index',examples)
    example_table['selection']=['strong overall' if j<3 else 'changing local peak (exploratory)' for j in range(len(examples))]
    example_table.to_csv(output/'examples.csv',index=False)
    np.savez_compressed(output/'cache/profiles.npz',full=full,local=local,lags=lags,starts=starts,stops=stops,
                        exposure=exposure,contacts=contacts,rate_all=rate_all,rate_eligible=rate_eligible,
                        block_centers=block_centers,block_exposure=n*dt,
                        block_licks=np.array([lick_counts[:,ids].sum(1) for ids in anchors]),examples=examples)
    settings=OmegaConf.to_container(cfg,resolve=True)
    settings.update(source_identity=source_identity,units=len(units),cues=len(cues),behavior_s=float(behavior.sum()*dt),
                    outside_cue_s=float(valid.sum()*dt),common_support_s=float(common.sum()*dt),
                    outside_cue_licks=lick_counts[:,valid].sum(1).tolist(),common_support_licks=lick_counts[:,common].sum(1).tolist(),
                    lag_convention='corr(lick_rate(t), spike_rate(t+lag)); negative = neurons lead licking',
                    exclusion='All recorded cues +/-3 s; full 150 ms smoothing and every lag support must avoid excluded intervals; no concatenation across gaps',
                    adjustment='Remove separate means from lick and spike rates in each 30-second block, using the same eligible anchor samples at each lag; pool residual correlations',
                    interpretation='Descriptive all-data exploration; overlapping 10-minute windows every 5 min can themselves create apparent smoothness; peak at +/-1 s is censored by search boundary')
    OmegaConf.save(OmegaConf.create(settings),output/'config.yaml')
    from src.experiments.tuning.lick_lag_drift_plot import plot
    plot(output,units,full,local,lags,starts,stops,exposure,contacts,rate_all,rate_eligible,examples,cfg)
    print(example_table.to_string(index=False),flush=True)
    print('Saved '+str(output),flush=True)
