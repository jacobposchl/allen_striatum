"""Rolling-response differences from a fixed early same-condition reference."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.condition_bout_response_timing import CONDITIONS


def response_change(responses, conditions, rolling_trials, reference_trials):
    """Return RMS changes in Hz and in fixed neuron-scale units.

    Responses have axes trial, neuron, time and are already baseline-subtracted.
    The fixed scale is RMS response, equally weighting the four conditions.
    Centered full rolling windows are compared with the first reference_trials
    of the same condition. Early windows intentionally overlap the reference.
    """
    responses = np.asarray(responses, dtype=float)
    conditions = np.asarray(conditions)
    if responses.ndim != 3 or not np.isfinite(responses).all():
        raise ValueError('Expected finite trial-by-neuron-by-time responses')
    if len(conditions) != len(responses) or rolling_trials < 1 or rolling_trials % 2 != 1 or reference_trials < 1:
        raise ValueError('Require an odd positive rolling window and positive reference count')
    if set(conditions) != set(CONDITIONS):
        raise ValueError('Expected all four choice/outcome conditions')
    changes = np.full(responses.shape[:2], np.nan)
    energies = []
    for condition in CONDITIONS:
        indices = np.flatnonzero(conditions == condition)
        if len(indices) < max(rolling_trials, reference_trials):
            raise ValueError(f'Insufficient trials for {condition}')
        curves = responses[indices]
        energies.append(np.mean(curves**2, axis=(0, 2)))
        reference = curves[:reference_trials].mean(axis=0)
        half = rolling_trials//2
        for current in range(half, len(indices)-half):
            averaged = curves[current-half:current+half+1].mean(axis=0)
            changes[indices[current]] = np.sqrt(np.mean((averaged-reference)**2, axis=-1))
    scale = np.sqrt(np.mean(energies, axis=0))
    scaled = np.full_like(changes, np.nan)
    active = scale > 0
    scaled[:, active] = changes[:, active]/scale[active]
    # A neuron with an identically zero response has zero change, not missing data.
    scaled[:, ~active] = changes[:, ~active]
    return changes, scaled, scale


def run(cfg):
    source, reference, output = map(resolve, [cfg.source, cfg.reference, cfg.output])
    units = pd.read_csv(source/'units.csv')
    rows = pd.read_csv(reference/'row_order.csv').sort_values('row_rank')
    if not units.id.is_unique or not rows.id.is_unique or set(units.id) != set(rows.id):
        raise ValueError('Fixed order must match the source population')
    order = pd.Index(units.id).get_indexer(rows.id)
    dt = float(cfg.bin_size_s)
    start, stop = float(cfg.baseline_start_s), float(cfg.response_stop_s)
    if not start < cfg.baseline_stop_s <= cfg.response_start_s < stop or dt <= 0:
        raise ValueError('Invalid baseline, response window, or bin width')
    for boundary in [cfg.baseline_stop_s, cfg.response_start_s, stop]:
        if not np.isclose((boundary-start)/dt, round((boundary-start)/dt)):
            raise ValueError('All interval boundaries must align with bin edges')
    edges = np.linspace(start, stop, round((stop-start)/dt)+1)
    centers = (edges[:-1]+edges[1:])/2
    baseline_bins = (centers >= start) & (centers < cfg.baseline_stop_s)
    response_bins = (centers >= cfg.response_start_s) & (centers < stop)
    events = pd.read_csv(source/'psth_bout_events.csv')
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events), dtype=bool)
        for low, high in recording.intervals('behavior')-origin:
            covered |= (events.onset_s+start >= low) & (events.onset_s+stop <= high)
        events = events.loc[covered].copy()
        if events.event_index.duplicated().any() or (events.groupby('trial_index').condition.nunique()!=1).any():
            raise ValueError('Expected unique bouts and one condition per trial')
        trials = events.groupby('trial_index').agg(onset_s=('onset_s','min'),
            condition=('condition','first'),bouts=('event_index','size')).sort_values('onset_s').reset_index()
        trials['condition_trial'] = trials.groupby('condition').cumcount()+1
        lookup = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        np.testing.assert_array_equal(np.bincount(lookup),trials.bouts)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id.astype(int),units.id.astype(int))
        event_edges = events.onset_s.to_numpy()[:,None]+edges
        responses = np.empty((len(trials),len(units),response_bins.sum()))
        baselines = np.empty((len(trials),len(units)))
        for u,source_row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(source_row))-origin
            if np.any(np.diff(spikes)<0):
                raise ValueError('Spike timestamps must be sorted')
            counts = np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            np.testing.assert_array_equal(counts.sum(axis=1),
                np.searchsorted(spikes,event_edges[:,-1],side='left')-
                np.searchsorted(spikes,event_edges[:,0],side='left'))
            rates = np.zeros((len(trials),len(centers)))
            np.add.at(rates,lookup,counts)
            rates /= trials.bouts.to_numpy()[:,None]*dt
            baselines[:,u] = rates[:,baseline_bins].mean(axis=-1)
            responses[:,u] = rates[:,response_bins]-baselines[:,u,None]
    changes, scaled, scale = response_change(responses,trials.condition,int(cfg.rolling_trials),int(cfg.reference_trials))
    output.mkdir(parents=True,exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/response_change.npz',
        baseline_relative_response_hz=responses,baseline_hz=baselines,
        rms_change_hz=changes,scaled_rms_change=scaled,neuron_scale_hz=scale,
        unit_ids=units.id.to_numpy(),row_order=order,response_times_s=centers[response_bins])
    trials.to_csv(output/'trials.csv',index=False)
    units.assign(response_scale_hz=scale).to_csv(output/'neuron_scales.csv',index=False)
    rows.to_csv(output/'row_order.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    plot(cfg,scaled[:,order],trials,output,units.id.to_numpy()[order])
    print(f'{len(units)} neurons; {np.count_nonzero(scale==0)} with identically zero responses',flush=True)
    for condition in CONDITIONS:
        print(f'{condition}: {trials.condition.eq(condition).sum()} trials',flush=True)


def response_change_order(values):
    """Group similar across-trial patterns; place constant trajectories last.

    Correlation distance emphasizes the pattern rather than its overall magnitude.
    The hierarchy supplies an order, not discrete neuron classes.
    """
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Ordering requires finite neuron-by-trial trajectories')
    variable = np.ptp(values,axis=1)>1e-10
    indices = np.flatnonzero(variable)
    if len(indices)>1:
        distances = np.clip(pdist(values[indices],metric='correlation'),0,2)
        indices = indices[leaves_list(linkage(distances,method='average',optimal_ordering=True))]
    constant = np.flatnonzero(~variable)
    constant = constant[np.argsort(values[constant].mean(axis=1),kind='stable')]
    return np.r_[indices,constant]


def plot_finite_drift(cfg):
    """Filter the original cached figure while preserving its order and color scale."""
    source = resolve(cfg.output)
    trials = pd.read_csv(source/'trials.csv')
    saved_order = pd.read_csv(source/'panel_row_order.csv')
    ids = saved_order.loc[saved_order.condition.eq(CONDITIONS[0])].sort_values('row_rank').unit_id.to_numpy()
    for condition in CONDITIONS:
        np.testing.assert_array_equal(ids, saved_order.loc[
            saved_order.condition.eq(condition)].sort_values('row_rank').unit_id)
    with np.load(source/'cache/response_change.npz') as cached:
        all_ids = cached['unit_ids']
        changes = cached['scaled_rms_change']
    indices = pd.Index(all_ids).get_indexer(ids)
    if (indices < 0).any() or len(np.unique(indices)) != len(all_ids):
        raise ValueError('Saved row order must match cached neuron IDs')
    with Recording(cfg.recording) as recording:
        metadata = recording.units.set_index('id').loc[ids]
    keep = np.isfinite(metadata.drift_ptp.to_numpy())
    destination = source/'finite_drift'
    destination.mkdir(exist_ok=True)
    upper = max(float(np.nanpercentile(changes, float(cfg.color_percentile))), 1e-12)
    plot(cfg, changes[:, indices[keep]], trials, destination, ids[keep],
         fixed_order=np.arange(keep.sum()), color_maximum=upper)
    metadata.loc[keep].to_csv(destination/'retained_units.csv')
    print(f'Finite drift_ptp: retained {keep.sum()}/{len(ids)} neurons; no added default_qc filter.')


def plot(cfg, changes, trials, output, unit_ids, fixed_order=None, color_maximum=None):
    plt.rcParams.update({'font.size':14,'axes.titlesize':18})
    fig,axes = plt.subplots(2,2,figsize=(14,10),sharey=True)
    upper = (float(np.nanpercentile(changes,float(cfg.color_percentile)))
             if color_maximum is None else float(color_maximum))
    upper = max(upper,1e-12)
    half = int(cfg.rolling_trials)//2
    reference_trials = int(cfg.reference_trials)
    panels = []
    for condition in CONDITIONS:
        indices = np.flatnonzero(trials.condition.eq(condition))
        stop = len(indices)-half
        values = changes[indices[half:stop]].T
        if not np.isfinite(values).all():
            raise ValueError('All full rolling windows must have defined changes')
        panels.append((condition, stop, values))
    # One ordering from all condition trajectories keeps neuron rows aligned.
    order = (response_change_order(np.concatenate([values for _, _, values in panels], axis=1))
             if fixed_order is None else np.asarray(fixed_order))
    row_tables = []
    for (condition, stop, values), ax in zip(panels, axes.ravel()):
        row_tables.append(pd.DataFrame({'condition':condition,'row_rank':np.arange(1,len(order)+1),
                                        'unit_id':np.asarray(unit_ids)[order]}))
        values = values[order]
        image = ax.imshow(values,aspect='auto',interpolation='nearest',cmap='viridis',
            vmin=0,vmax=upper,extent=[half+.5,stop+.5,len(values)+.5,.5])
        ax.axvline(reference_trials+.5,color='white',lw=1,ls='--',alpha=.8)
        ax.set(title=condition.replace('_',' · ').upper(),yticks=[],
               xticks=np.r_[half+1,np.arange(25,stop+1,25)])
    fig.subplots_adjust(left=.07,right=.86,bottom=.12,top=.80,hspace=.22,wspace=.13)
    fig.suptitle('Lick-relative response change within trial types',fontsize=25,y=.97)
    fig.text(.465,.915,f'{cfg.rolling_trials}-trial rolling mean vs first {reference_trials} same-type trials',
             ha='center',fontsize=14)
    fig.text(.465,.875,'Baseline: −2 to −0.5 s · Response: −0.5 to +3 s · 100-ms bins',
             ha='center',fontsize=13)
    fig.supylabel('Neurons',x=.018,y=.475,fontsize=21)
    fig.supxlabel('Trials – chronological',x=.465,y=.035,fontsize=20)
    cax = fig.add_axes([.9,.25,.018,.48])
    bar = fig.colorbar(image,cax=cax,extend='max')
    bar.set_label('Difference from early response / neuron scale (RMS)',fontsize=16,labelpad=12)
    path = output/'condition_bout_response_change.png'
    fig.savefig(path,dpi=180)
    plt.close(fig)
    pd.concat(row_tables,ignore_index=True).to_csv(output/'panel_row_order.csv',index=False)
    print(f'{path}\nColor maximum: {upper:.3g} ({cfg.color_percentile:g}th percentile)',flush=True)
