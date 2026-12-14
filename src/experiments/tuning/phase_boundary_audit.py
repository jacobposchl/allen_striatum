"""Audit peak discretization, phase cutoffs and extended bout response shapes."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.data.recording import Recording
from .bout_event_peak_timing import peak_timing
from .peak_timing_transitions import peak_states, transition_codes, sequence_distance, fit_groups

COLORS = {1: '#0072b2', 2: '#d55e00', 3: '#8a49ad'}


def extract_fine_responses(cfg, original, units, trials, bouts):
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    margin = np.ceil(4 * sigma / dt) * dt
    start, stop = float(cfg.response_start_s) - margin, float(cfg.response_stop_s) + margin
    edges = np.linspace(start, stop, int(round((stop - start) / dt)) + 1)
    times = (edges[:-1] + edges[1:]) / 2
    display = (times >= cfg.response_start_s) & (times < cfg.response_stop_s)
    search = (times >= cfg.peak_start_s) & (times < cfg.peak_stop_s)
    anchors = bouts[['onset_s', 'offset_s']].to_numpy()
    latency = np.full((len(units), len(trials), 2), np.nan)
    boundary = np.zeros(latency.shape, dtype=bool)
    extended_peak = np.full_like(latency, np.nan)
    mean_curves = np.full((len(units), 2, display.sum()), np.nan)
    continuing = np.zeros(latency.shape, dtype=bool)
    with Recording(original.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        covered = np.zeros(anchors.shape, dtype=bool)
        for lower, upper in bounds:
            covered |= (anchors + start >= lower) & (anchors + stop <= upper)
        keep = covered.all(axis=1)
        events = bouts.loc[keep].copy()
        event_trials = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        assert (event_trials >= 0).all()
        counts = np.bincount(event_trials, minlength=len(trials))
        event_edges = anchors[keep, :, None] + edges
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id, units.id)
        for u, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            spike_counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=-1)
            curves = gaussian_filter1d(spike_counts / dt, sigma / dt, axis=-1,
                                       mode='constant', truncate=4)
            summed = np.zeros((len(trials), 2, len(times)))
            np.add.at(summed, event_trials, curves)
            rates = np.divide(summed, counts[:, None, None],
                              out=np.full_like(summed, np.nan), where=counts[:, None, None] > 0)
            latency[u], boundary[u] = peak_timing(rates[..., search], times[search])
            extended_peak[u], _ = peak_timing(rates[..., display], times[display])
            mean_curves[u] = np.nanmean(rates[..., display], axis=0)
            outside = (times > cfg.peak_stop_s) & display
            continuing[u] = (rates[..., outside].max(axis=-1) > rates[..., search].max(axis=-1))
            if (u + 1) % 50 == 0 or u + 1 == len(units):
                print(f'Finer spike responses: {u+1}/{len(units)} neurons', flush=True)
    print(f'Extended coverage retained {keep.sum()}/{len(bouts)} bouts and {(counts>0).sum()}/{len(trials)} trials.', flush=True)
    return latency, boundary, extended_peak, mean_curves, times[display], continuing, counts, keep


def sensitivity(latencies, units, trials, thresholds, clustering):
    rows, assignments = [], []
    adjacent = np.diff(trials.trial_index) == 1
    original_labels = units.cluster.to_numpy()
    for representation, latency in latencies.items():
        reference_states = peak_states(latency, .1)
        valid = np.isfinite(latency)
        for threshold in thresholds:
            states = peak_states(latency, float(threshold))
            codes = transition_codes(states, adjacent)
            distance, support = sequence_distance(codes, int(clustering.minimum_pair_overlap))
            tree = linkage(squareform(distance), method='complete', optimal_ordering=True)
            labels = cut_tree(tree, n_clusters=3).ravel()
            chosen, score, _, _ = fit_groups(distance, int(clustering.minimum_cluster_size))
            rows.append(dict(representation=representation,threshold_ms=threshold*1000,
                state_changed_fraction=float((states[valid] != reference_states[valid]).mean()),
                fixed3_ari_vs_original=adjusted_rand_score(original_labels,labels),
                fixed3_silhouette=silhouette_score(distance,labels,metric='precomputed'),
                chosen_clusters=len(np.unique(chosen)),chosen_silhouette=score,
                chosen_ari_vs_original=adjusted_rand_score(original_labels,chosen)))
            assignments.extend(dict(unit_id=int(unit),representation=representation,
                threshold_ms=threshold*1000,fixed3_cluster=int(label),chosen_cluster=int(chosen_label))
                for unit,label,chosen_label in zip(units.id,labels,chosen))
            if representation == 'Original 100 ms bins' and np.isclose(threshold,.1):
                assert adjusted_rand_score(original_labels,labels) == 1
    return pd.DataFrame(rows), pd.DataFrame(assignments)


def distributions(latencies, boundaries, units):
    records, stats = [], []
    for representation, latency in latencies.items():
        width = .1 if representation == 'Original 100 ms bins' else .02
        edges = np.linspace(-.5,.5,int(round(1/width))+1)
        for event_index,event in enumerate(['onset','offset']):
            for group in [1,2,3]:
                subset = latency[units.cluster.eq(group),:,event_index]
                histograms = []
                for values in subset:
                    values = values[np.isfinite(values)]
                    counts = np.histogram(values, bins=edges)[0]
                    histograms.append(counts / max(len(values),1))
                mean = np.mean(histograms,axis=0)
                for left,right,p in zip(edges[:-1],edges[1:],mean):
                    records.append(dict(representation=representation,event=event,cluster=group,
                        left_s=left,right_s=right,probability=p,density_per_s=p/width))
                finite = np.isfinite(subset)
                stats.append(dict(representation=representation,event=event,cluster=group,
                    defined_peaks=int(finite.sum()),total_neuron_trials=int(subset.size),
                    boundary_fraction=float(boundaries[representation][units.cluster.eq(group),:,event_index].sum()/finite.sum()),
                    near_fraction=float((np.abs(subset[finite])<=.1+1e-9).mean()),
                    within_20ms_of_cutoff_fraction=float((np.abs(np.abs(subset[finite])-.1)<=.0200001).mean())))
    return pd.DataFrame(records),pd.DataFrame(stats)


def plots(output, histograms, comparison, units, means, times):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import ListedColormap

    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
    for row,event in enumerate(['onset','offset']):
        for col,representation in enumerate(['Original 100 ms bins','Finer 20 ms bins']):
            ax=axes[row,col]
            ax.axvspan(-.1,.1,color='#a1d99b',alpha=.15)
            for cutoff in [-.1,.1]:ax.axvline(cutoff,color='#555',ls='--',lw=1)
            for group,color in COLORS.items():
                part=histograms.loc[(histograms.representation==representation)&(histograms.event==event)&(histograms.cluster==group)]
                edges=np.r_[part.left_s.to_numpy(),part.right_s.iloc[-1]]
                ax.stairs(part.density_per_s,edges,color=color,lw=1.8,label=f'C{group}')
            ax.set_title(f'Bout {event} · {representation}',fontsize=13)
            ax.set_xlim(-.5,.5)
            ax.set_xlabel(f'Peak time from bout {event} (s)')
            if col==0:ax.set_ylabel('Peak-time density (1/s)')
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Do the phase cutoffs separate timing modes?',fontsize=20,y=.98)
    fig.legend(handles=[Line2D([],[],color=color,label=f'C{group} · {(units.cluster==group).sum()} neurons',lw=2) for group,color in COLORS.items()],loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.subplots_adjust(left=.08,right=.98,top=.84,bottom=.13,hspace=.35,wspace=.12)
    fig.text(.5,.055,'Dashed lines: original ±100 ms cutoffs · Equal-neuron distributions over individual trials · Same 100 ms Gaussian smoothing',ha='center',fontsize=10)
    fig.text(.5,.025,'No across-trial averaging · Finer estimates remain discretized at 20 ms · Edge maxima may lie beyond the search window',ha='center',fontsize=10,color='#555')
    fig.savefig(output/'peak_timing_distribution_audit.png',dpi=190,facecolor='white');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for representation,color in [('Original 100 ms bins','#555555'),('Finer 20 ms bins','#168a8a')]:
        part=comparison.loc[comparison.representation==representation]
        for ax,field,factor in zip(axes,['state_changed_fraction','fixed3_ari_vs_original','chosen_clusters'],[100,1,1]):
            ax.plot(part.threshold_ms,part[field]*factor,'o-',color=color,label=representation,lw=1.8)
    for ax in axes:
        ax.axvline(100,color='#aaa',ls='--',lw=1)
        ax.set_xlabel('Near-phase half-width (ms)')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set(title='How many phase labels change?',ylabel='Changed vs ±100 ms in the same resolution (%)')
    axes[1].set(title='Do the original groups persist?',ylabel='Adjusted Rand agreement · fixed three clusters',ylim=(-.05,1.05))
    axes[2].set(title='How many groups are selected?',ylabel='Groups selected by original silhouette rule',yticks=range(2,9))
    axes[0].legend(frameon=False,fontsize=10)
    fig.suptitle('December 10 · Sensitivity to the phase cutoff',fontsize=21,y=.98)
    fig.subplots_adjust(left=.06,right=.985,top=.81,bottom=.22,wspace=.30)
    fig.text(.5,.065,'Same 145 neurons · Original transition-distance and complete-linkage method · ARI: 1 = identical grouping, 0 = chance-level agreement',ha='center',fontsize=11)
    fig.text(.5,.025,'Group numbers are arbitrary; agreement accounts for renumbering. Changing bin resolution also changes peak estimation.',ha='center',fontsize=10,color='#555')
    fig.savefig(output/'phase_threshold_sensitivity.png',dpi=190,facecolor='white');plt.close(fig)

    order=np.argsort(units.display_rank.to_numpy())
    grouped=units.iloc[order]
    fig=plt.figure(figsize=(14,8))
    grid=fig.add_gridspec(1,4,width_ratios=[.025,1,.025,1],left=.085,right=.93,bottom=.14,top=.82,wspace=.035)
    for e,event in enumerate(['onset','offset']):
        strip=fig.add_subplot(grid[0,2*e])
        strip.imshow(grouped.cluster.to_numpy()[:,None],aspect='auto',cmap=ListedColormap(list(COLORS.values())),vmin=1,vmax=3)
        strip.set_xticks([]);strip.set_yticks([])
        ax=fig.add_subplot(grid[0,2*e+1])
        curves=means[order,e]
        minimum=curves.min(axis=-1,keepdims=True);span=np.ptp(curves,axis=-1,keepdims=True)
        normalized=np.divide(curves-minimum,span,out=np.zeros_like(curves),where=span>0)
        im=ax.imshow(normalized,aspect='auto',origin='upper',interpolation='nearest',cmap='magma',vmin=0,vmax=1,
                     extent=[times[0]-.01,times[-1]+.01,len(order)+.5,.5])
        for time in [-.1,.1]:ax.axvline(time,color='#98fb98',ls='--',lw=.9)
        ax.axvline(0,color='white',lw=1);ax.axvline(.5,color='#999999',ls=':',lw=1.2)
        for boundary in np.flatnonzero(np.diff(grouped.cluster))+1:ax.axhline(boundary+.5,color='white',lw=1)
        centers=[np.flatnonzero(grouped.cluster.to_numpy()==g).mean()+1 for g in COLORS]
        ax.set_yticks(centers,[f'C{g}' for g in COLORS])
        ax.set(title=f'Aligned to bout {event}',xlabel=f'Time from bout {event} (s)')
        if e==0:ax.set_ylabel('Neurons · Original cluster order')
    cax=fig.add_axes([.947,.23,.015,.48]);fig.colorbar(im,cax=cax,label='Within-neuron response range (0–1)')
    fig.suptitle('December 10 · Full response shapes beyond the peak-search window',fontsize=20,y=.97)
    fig.text(.5,.91,'One row = one neuron’s trial-averaged firing curve · Same neuron order in both panels',ha='center',fontsize=12)
    fig.text(.5,.055,'Green dashed: ±100 ms phase cutoffs · White: aligned event · Gray dotted: old +0.5 s search limit',ha='center',fontsize=11)
    fig.text(.5,.025,'20 ms bins · 100 ms Gaussian smoothing · Each row independently scaled per alignment; amplitudes are not comparable.',ha='center',fontsize=10,color='#555')
    fig.savefig(output/'extended_bout_response_shapes.png',dpi=190,facecolor='white');plt.close(fig)


def run(config):
    cfg=OmegaConf.load(config);source=Path(cfg.source);output=Path(cfg.output)
    output.mkdir(parents=True,exist_ok=True)
    clustering=OmegaConf.load(source/'transition_sequences/config.yaml')
    original=OmegaConf.load(source/'config.yaml')
    all_units=pd.read_csv(source/'transition_sequences/neuron_clusters.csv')
    units=all_units.loc[all_units.cluster>0].reset_index(drop=True)
    trials=pd.read_csv(source/'trials.csv');bouts=pd.read_csv(source/'included_bouts.csv')
    with np.load(source/'cache/peak_timing.npz') as z:
        selected=pd.Index(z['unit_ids']).get_indexer(units.id)
        assert (selected>=0).all()
        coarse,coarse_edge=peak_timing(z['trial_rate_hz'][:,selected],z['offsets_s'])
    coarse=coarse.transpose(1,0,2);coarse_edge=coarse_edge.transpose(1,0,2)
    fine,fine_edge,extended,means,times,continuing,counts,keep=extract_fine_responses(cfg,original,units,trials,bouts)
    latencies={'Original 100 ms bins':coarse,'Finer 20 ms bins':fine}
    boundaries={'Original 100 ms bins':coarse_edge,'Finer 20 ms bins':fine_edge}
    comparison,assignments=sensitivity(latencies,units,trials,cfg.thresholds_s,clustering)
    histograms,stats=distributions(latencies,boundaries,units)
    comparison.to_csv(output/'threshold_sensitivity.csv',index=False)
    assignments.to_csv(output/'threshold_cluster_assignments.csv',index=False)
    histograms.to_csv(output/'peak_time_histograms.csv',index=False)
    stats.to_csv(output/'peak_estimate_summary.csv',index=False)
    bouts.assign(extended_window_covered=keep).to_csv(output/'bout_coverage.csv',index=False)
    cache=output/'cache';cache.mkdir(exist_ok=True)
    np.savez_compressed(cache/'finer_peak_audit.npz',unit_ids=units.id.to_numpy(),trial_ids=trials.trial_index.to_numpy(),
                        fine_latency_s=fine,fine_boundary=fine_edge,extended_peak_s=extended,
                        mean_curves_hz=means,times_s=times,higher_response_after_half_second=continuing,
                        bouts_per_trial=counts)
    plots(output,histograms,comparison,units,means,times)
    summaries=[]
    for e,event in enumerate(['onset','offset']):
        valid=np.isfinite(coarse[...,e])&np.isfinite(fine[...,e])
        old_states=peak_states(coarse[...,e]);new_states=peak_states(fine[...,e])
        old_edge=coarse_edge[...,e]&valid
        summaries.append(dict(event=event,paired_defined=int(valid.sum()),
            original_boundary_fraction=float(coarse_edge[...,e].sum()/np.isfinite(coarse[...,e]).sum()),
            refined_boundary_fraction=float(fine_edge[...,e].sum()/np.isfinite(fine[...,e]).sum()),
            changed_phase_at_100ms=float((old_states[valid]!=new_states[valid]).mean()),
            median_peak_difference_ms=float(np.median(np.abs(coarse[...,e][valid]-fine[...,e][valid]))*1000),
            response_higher_after_500ms_fraction=float(continuing[...,e][valid].mean()),
            original_boundary_with_higher_later_response=float(continuing[...,e][old_edge].mean())))
    paired=pd.DataFrame(summaries);paired.to_csv(output/'resolution_comparison.csv',index=False)
    OmegaConf.save(cfg,output/'config.yaml')
    (output/'methods.txt').write_text(
        'Audit original 145 clustered neurons; hold membership cohort fixed. Original source uses '
        'single-trial 100 ms spike bins, sigma=100 ms Gaussian smoothing, peaks within +/-0.5 s. '
        'Original memberships and baseline fixed-three-cluster fit must have ARI exactly 1. '
        'Re-extract raw spikes using 20 ms bins and the same sigma=100 ms, preserving within-trial '
        'bout averaging. Require full observed -0.9 to +3.4 s coverage around both alignments; '
        'excluded bouts and trial support recorded. No across-trial averaging for peak estimation. '
        'Refined peaks use same +/-0.5 s search; extended -0.5 to +3 s curves expose later activity, '
        'which may include subsequent bouts, events or trials. They do not isolate a causal bout response. '
        'No data before -0.5 s displayed: early boundary truncation remains unresolved. '
        'Peak distributions average per-neuron normalized histograms, equal neuron weight; no '
        'additional histogram smoothing. These are descriptive distributions, not a formal test '
        'of three modes; pooled modes would not establish modes within every neuron. '
        'Threshold sweeps keep neurons and clustering distance/algorithm fixed; separately report '
        'ARI for fixed three-way cuts and group counts reselected by original silhouette/min-size rule. '
        'Refined-vs-original changes reflect resolution and any coverage exclusions, not thresholds alone. '
        'Missing peaks stay undefined; same >=50 jointly defined pairwise overlap rule; no ordinal '
        'phase distances. All outcomes/choices pooled. Original clustering used these responses, '
        'so group separation is not independent validation. Heatmaps use trial-averaged curves, '
        'scaled to each neuron/alignment minimum and maximum, not evidence of individual-trial modes.\n')
    report=paired.to_string(index=False)+'\n\n'+comparison.to_string(index=False)+'\n'
    (output/'results_summary.txt').write_text(report)
    print(report,flush=True)
    print(output,flush=True)
