"""Random upper-half neurons, displayed as row-z-scored firing-rate heatmaps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, FuncNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.single_unit_bout_evolution import CONDITIONS, bout_end_summary
from src.experiments.tuning.pooled_bout_response_timing import dominant_timing


def population_peak_times(cfg, selected, trials):
    """Average same-condition trials before finding baseline-relative peak timing."""
    source = resolve(cfg.population_timing)
    settings = OmegaConf.load(source / 'config.yaml')
    for key in ['recording', 'source', 'baseline_start_s', 'baseline_stop_s']:
        if settings[key] != cfg[key]:
            raise ValueError(f'Population timing has a different {key}')
    window = int(cfg.peak_rolling_trials)
    if window < 1 or float(cfg.peak_threshold_hz) < 0:
        raise ValueError('Peak window must be positive and threshold nonnegative')
    reference_trials = pd.read_csv(source / 'trials.csv')
    dt, sigma = float(settings.bin_size_s), float(settings.smooth_sigma_s)
    margin = np.ceil(4 * sigma / dt) * dt
    start = min(float(settings.baseline_start_s), float(settings.response_start_s) - margin)
    stop = float(settings.response_stop_s) + margin
    edges = np.linspace(start, stop, round((stop-start)/dt)+1)
    centers = (edges[:-1]+edges[1:])/2
    baseline = (centers >= settings.baseline_start_s) & (centers < settings.baseline_stop_s)
    search = (centers >= settings.response_start_s) & (centers < settings.response_stop_s)
    events = pd.read_csv(resolve(cfg.source) / 'psth_bout_events.csv')
    peaks = np.full((len(selected), len(trials)), np.nan)
    amplitudes = np.full_like(peaks, np.nan)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events), dtype=bool)
        for low, high in recording.intervals('behavior') - origin:
            covered |= (events.onset_s+start >= low) & (events.onset_s+stop <= high)
        events = events.loc[covered]
        lookup = pd.Index(reference_trials.trial_index).get_indexer(events.trial_index)
        if (lookup < 0).any():
            raise ValueError('Peak events do not match the population trial table')
        np.testing.assert_array_equal(np.bincount(lookup), reference_trials.bouts)
        np.testing.assert_array_equal(reference_trials.condition.iloc[lookup], events.condition)
        event_edges = events.onset_s.to_numpy()[:,None] + edges
        for u, unit in enumerate(selected.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row))-origin
            counts = np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            rates = np.zeros((len(reference_trials),len(centers)))
            np.add.at(rates,lookup,counts)
            rates = (rates/reference_trials.bouts.to_numpy()[:,None]/dt).astype(np.float32)
            for condition in CONDITIONS:
                indices = np.flatnonzero(reference_trials.condition.eq(condition))
                if len(indices) < window:
                    continue
                averaged = np.lib.stride_tricks.sliding_window_view(
                    rates[indices],window,axis=0).mean(axis=-1,dtype=float)
                smoothed = gaussian_filter1d(averaged,sigma/dt,axis=-1) if sigma else averaged
                times, changes = dominant_timing(smoothed[:,search],
                    averaged[:,baseline].mean(axis=-1),centers[search])
                # For ten trials, place the window at its fifth trial: four before, five after.
                before = (window-1)//2
                centers_in_trials = indices[before:before+len(averaged)]
                target = pd.Index(trials.trial_index).get_indexer(
                    reference_trials.trial_index.iloc[centers_in_trials])
                if (target < 0).any():
                    raise ValueError('Peak trials are missing from example heatmaps')
                amplitudes[u,target] = changes
                times[np.abs(changes) <= float(cfg.peak_threshold_hz)] = np.nan
                peaks[u,target] = times
    return peaks, amplitudes


def run(cfg):
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    ordered = pd.read_csv(resolve(cfg.reference) / 'row_order.csv').sort_values('row_rank')
    if not ordered.id.is_unique or set(ordered.id) != set(units.id):
        raise ValueError('Reference order must contain exactly the source population')
    upper_half = ordered.iloc[:len(ordered)//2]
    count = int(cfg.number_of_examples)
    if not 1 <= count <= len(upper_half):
        raise ValueError('Example count must fit the upper half of the population')
    rng = np.random.default_rng(int(cfg.seed))
    positions = [int(rng.choice(part)) for part in np.array_split(np.arange(len(upper_half)), count)]
    additional = int(cfg.additional_examples)
    remaining = np.setdiff1d(np.arange(len(upper_half)), positions)
    if not 0 <= additional <= len(remaining):
        raise ValueError('Additional examples must fit the remaining upper-half population')
    # Add examples in batches of six so extending the gallery preserves earlier selections.
    while additional:
        batch = min(additional, 6)
        remaining = np.setdiff1d(np.arange(len(upper_half)), positions)
        positions += [int(rng.choice(part)) for part in np.array_split(remaining, batch)]
        additional -= batch
    ranks = upper_half.iloc[positions].set_index('id').row_rank
    selected = units.set_index('id').loc[ranks.index].reset_index()
    selected['row_rank'] = ranks.to_numpy()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output / 'selected_units.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')

    start, stop, dt = float(cfg.response_start_s), float(cfg.response_stop_s), float(cfg.bin_size_s)
    window, minimum = int(cfg.rolling_trials), int(cfg.minimum_trials)
    if dt <= 0 or start >= stop or not np.isclose((stop-start)/dt, round((stop-start)/dt)):
        raise ValueError('The display window must contain an integer number of bins')
    if window < 1 or window % 2 != 1 or not 1 <= minimum <= window:
        raise ValueError('Invalid centered trial window')
    if cfg.smooth_sigma_s != 0 or cfg.normalization != 'row_zscore':
        raise ValueError('Expected row z-scores without temporal smoothing of the heatmap')
    if float(cfg.zscore_limit) <= 0:
        raise ValueError('The z-score color limit must be positive')
    edges = np.linspace(start, stop, round((stop-start)/dt)+1)
    events = pd.read_csv(resolve(cfg.source) / 'psth_bout_events.csv')
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        covered = np.zeros(len(events), dtype=bool)
        for low, high in recording.intervals('behavior') - origin:
            covered |= (events.onset_s+start >= low) & (events.onset_s+stop <= high)
        events = events.loc[covered].copy()
        if events.event_index.duplicated().any() or (events.groupby('trial_index').condition.nunique() != 1).any():
            raise ValueError('Expected unique bouts and a single condition per trial')
        trials = events.groupby('trial_index').agg(onset_s=('onset_s','min'),
                    condition=('condition','first'), bouts=('event_index','size')).reset_index()
        trials = trials.sort_values('onset_s').reset_index(drop=True)
        trials['condition_trial'] = trials.groupby('condition').cumcount()+1
        lookup = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        np.testing.assert_array_equal(np.bincount(lookup), trials.bouts)
        event_edges = events.onset_s.to_numpy()[:,None] + edges
        trial_counts = np.zeros((len(selected),len(trials),len(edges)-1))
        for u,unit in enumerate(selected.itertuples()):
            if int(recording.units.iloc[unit.source_unit_row].id) != unit.id:
                raise ValueError('Neuron identity does not match its recording row')
            spikes = recording.spikes(int(unit.source_unit_row))-origin
            if np.any(np.diff(spikes)<0):
                raise ValueError('Unsorted spike times')
            counts = np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=1)
            np.testing.assert_array_equal(counts.sum(axis=1),
                np.searchsorted(spikes,event_edges[:,-1],side='left')-
                np.searchsorted(spikes,event_edges[:,0],side='left'))
            np.add.at(trial_counts[u], lookup, counts)
        # Equal bout weights within a trial; equal trial weights across neighbors.
        trial_counts /= trials.bouts.to_numpy()[None,:,None]
    trials.to_csv(output/'trials.csv',index=False)
    _,bout_ends = bout_end_summary(cfg)
    bout_ends.to_csv(output/'bout_offsets.csv',index=False)
    displayed = np.empty_like(trial_counts)
    for condition in CONDITIONS:
        indices = np.flatnonzero(trials.condition.eq(condition))
        if len(indices)<minimum:
            raise ValueError(f'Insufficient trials for {condition}')
        for u in range(len(selected)):
            displayed[u,indices] = pd.DataFrame(trial_counts[u,indices]).rolling(
                window,center=True,min_periods=minimum).mean().to_numpy()
    if not np.isfinite(displayed).all() or (displayed<0).any():
        raise ValueError('All displayed count estimates must be defined and nonnegative')
    (output/'cache').mkdir(exist_ok=True)
    peak_times, peak_changes = population_peak_times(cfg, selected, trials)
    rates = displayed / dt
    centered = rates - rates.mean(axis=-1,keepdims=True)
    deviation = rates.std(axis=-1,keepdims=True)
    # Flat rows have undefined z-scores and remain blank.
    zscores = np.divide(centered,deviation,out=np.full_like(rates,np.nan),where=deviation>1e-10)
    np.savez_compressed(output/'cache/firing_rates.npz',trial_mean_rates_hz=trial_counts/dt,
                        peak_times_s=peak_times,peak_changes_hz=peak_changes,
                        displayed_mean_rates_hz=rates,row_zscores=zscores,
                        edges_s=edges,unit_ids=selected.id.to_numpy())
    for u,unit in enumerate(selected.itertuples()):
        plot(cfg,unit,zscores[u],trials,edges,bout_ends,peak_times[u])
    print(selected[['id','row_rank','ccf_acronym','label']].to_string(index=False))


def plot(cfg, unit, values, trials, edges, bout_ends, peak_times=None, count_maximum=None):
    plt.rcParams.update({'font.size':13})
    fig,axes = plt.subplots(2,2,figsize=(13,10),sharex=True)
    spike_counts = cfg.get('display_metric','row_zscore') == 'spike_count'
    if spike_counts:
        cmap = LinearSegmentedColormap.from_list('white_red',
            ['#ffffff','#fee0d2','#fc9272','#de2d26','#99000d'],N=1024)
        norm = FuncNorm((np.log1p,np.expm1),vmin=0,vmax=count_maximum)
    else:
        cmap = plt.get_cmap('RdBu_r').copy()
        limit = float(cfg.zscore_limit)
        norm = Normalize(vmin=-limit,vmax=limit)
    cmap.set_bad('white')
    show_baseline = edges[0] < cfg.baseline_stop_s and edges[-1] > cfg.baseline_start_s
    baseline_color = '#b57a10'
    for condition,ax in zip(CONDITIONS,axes.ravel()):
        indices = np.flatnonzero(trials.condition.eq(condition))
        n = len(indices)
        image = ax.pcolormesh(edges,np.arange(n+1)+.5,np.ma.masked_invalid(values[indices]),
                             shading='flat',cmap=cmap,norm=norm)
        ends = bout_ends.loc[bout_ends.condition.eq(condition)]
        np.testing.assert_array_equal(ends.trial_index,trials.trial_index.iloc[indices])
        ax.axvline(ends.trial_duration_s.mean(),color='#7b3294',lw=2)
        if peak_times is not None:
            ax.scatter(peak_times[indices],np.arange(n)+1,s=12,color='#0072b2',
                       edgecolors='white',linewidths=.3,zorder=6)
        ax.axvline(0,color='#239447',lw=2)
        if show_baseline:
            ax.add_patch(Rectangle((cfg.baseline_start_s,.5),cfg.baseline_stop_s-cfg.baseline_start_s,n,
                                  facecolor='none',edgecolor=baseline_color,lw=1.5,zorder=5))
            ax.axvline(cfg.baseline_stop_s,color=baseline_color,lw=1.1,ls='--')
        if cfg.get('selection_condition') == condition:
            for boundary in [cfg.selection_first_trial-.5,cfg.selection_last_trial+.5]:
                ax.axhline(boundary,color='#222222',lw=1,ls='--',zorder=7)
        ticks = np.unique(np.r_[1,np.arange(25,n,25),n])
        if len(ticks)>2 and ticks[-1]-ticks[-2]<10:
            ticks = np.delete(ticks,-2)
        ax.set(ylim=(n+.5,.5),xlim=(edges[0],edges[-1]),yticks=ticks,
               title=condition.replace('_',' · ').title())
        time_ticks = [v for v in [-2,-1,-.5,0,1,2,3] if edges[0]<=v<=edges[-1]]
        ax.set_xticks(time_ticks,labels=[f'{v:g}'.replace('-','−') for v in time_ticks])
        ax.title.set_fontsize(17)
        ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.09,right=.84,bottom=.12,top=.79,hspace=.24,wspace=.20)
    group = getattr(unit,'change_group','')
    rank_label = cfg.get('rank_label','Rank')
    title = f'Unit {int(unit.id)} · {rank_label} {int(unit.row_rank)} · {unit.ccf_acronym} · {unit.label}'
    fig.suptitle(f'{group} · {title}' if group else title,fontsize=20 if group else 23,y=.98)
    subtitle = (f'100-ms spike counts · {cfg.rolling_trials}-trial average · White = zero · Log1p colors'
                if spike_counts else f'100-ms firing rate · {cfg.rolling_trials}-trial average · Row z-scored (−2 to +3 s)')
    fig.text(.465,.925,subtitle,
             ha='center',fontsize=13)
    handles = [Patch(facecolor='none',edgecolor=baseline_color,label='Baseline: −2 to −0.5 s'),
               Line2D([0],[0],color='#239447',lw=2,label='Bout onset'),
               Line2D([0],[0],color='#7b3294',lw=2,label='mean offset')]
    if not show_baseline:
        handles.pop(0)
    if peak_times is not None:
        handles.insert(2,Line2D([0],[0],color='#0072b2',marker='o',linestyle='none',markersize=5,
                      label=f'Peak |ΔFR| > {cfg.peak_threshold_hz:g} Hz ({cfg.peak_rolling_trials}-trial mean)'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.465,.885),ncol=2 if peak_times is not None else 3,
               frameon=False,fontsize=12,columnspacing=2)
    fig.supxlabel('Time from bout onset (s)',x=.465,y=.035,fontsize=19)
    fig.supylabel('Trials – chronological',x=.02,y=.46,fontsize=19)
    cax = fig.add_axes([.89,.25,.018,.46])
    if spike_counts:
        ticks = [v for v in [0,.5,1,2,5,10,20] if v<=norm.vmax]
        bar = fig.colorbar(image,cax=cax,ticks=ticks)
        bar.ax.set_yticklabels([f'{v:g}' for v in ticks])
        bar.set_label('Mean spikes / 100-ms bin (log1p scale)',fontsize=15,labelpad=12)
    else:
        bar = fig.colorbar(image,cax=cax,extend='both')
        bar.set_label('Trial avg FR; row z-scored',fontsize=15,labelpad=12)
    suffix = 'spike_counts' if spike_counts else 'row_zscore'
    path = resolve(cfg.output)/f'unit_{int(unit.id)}_{suffix}.png'
    fig.savefig(path,dpi=180)
    plt.close(fig)
    print(path,flush=True)
