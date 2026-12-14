"""Outcome comparisons matched on bout duration and choice, independent of spikes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.bout_event_peak_timing import peak_timing

OUTCOMES = ['Rewarded', 'Omission']
COLORS = ['#d55e00', '#2478b4']
EVENT_COLORS = ['#238b45', '#7b3294']


def match_bouts(events, caliper, time_caliper=None):
    """Maximize one-to-one matches within choice, then minimize duration mismatch."""
    pairs = []
    for choice in ['left', 'right']:
        reward = events.index[events.choice.eq(choice) & events.reward].to_numpy()
        omission = events.index[events.choice.eq(choice) & ~events.reward].to_numpy()
        if not len(reward) or not len(omission):
            continue
        duration = abs(events.duration_s.to_numpy()[reward, None] - events.duration_s.to_numpy()[omission])
        elapsed = abs(events.onset_s.to_numpy()[reward, None] - events.onset_s.to_numpy()[omission])
        allowed = duration <= caliper + 1e-10
        if time_caliper is not None:
            allowed &= elapsed <= time_caliper
        # Dummy assignments make unmatched trials explicit. Their penalty dominates
        # all possible real costs, prioritizing the number of valid pairs.
        cost = duration / caliper + 1e-6 * elapsed / max(events.onset_s.max(), 1.)
        penalty = (len(events) + 1) * 2.
        cost = np.where(allowed, cost, penalty * 100)
        rows, cols = linear_sum_assignment(np.c_[cost, np.full((len(reward), len(reward)), penalty)])
        real = cols < len(omission)
        for r, c in zip(rows[real], cols[real]):
            if not allowed[r, c]:
                raise ValueError('Invalid assignment escaped dummy matching')
            pairs.append((int(reward[r]), int(omission[c])))
    if not pairs:
        raise ValueError('No matched bouts')
    pairs = np.array(pairs)
    if any(len(np.unique(pairs[:, c])) != len(pairs) for c in range(2)):
        raise ValueError('Matching reused a trial')
    return pairs


def pair_table(events, pairs):
    result = pd.DataFrame({'pair': np.arange(1, len(pairs)+1)})
    for o, label in enumerate(['reward', 'omission']):
        selected = events.iloc[pairs[:, o]].reset_index(drop=True)
        for column in ['event_index', 'trial_index', 'choice', 'onset_s', 'offset_s', 'duration_s']:
            result[f'{label}_{column}'] = selected[column]
    result['duration_difference_s'] = result.reward_duration_s - result.omission_duration_s
    result['time_difference_min'] = (result.reward_onset_s - result.omission_onset_s) / 60
    return result


def mark_boundaries(ax, durations, alignment, outcome_durations=None):
    """Exact aligned boundary, with median and IQR of the other boundary."""
    ax.axvline(0, color=EVENT_COLORS[alignment], lw=1.7, zorder=3)
    other = 1 - alignment
    samples = [durations] if outcome_durations is None else outcome_durations
    for sample, style in zip(samples, ['--', ':']):
        locations = np.asarray(sample) * (1 if alignment == 0 else -1)
        q25, median, q75 = np.quantile(locations, [.25, .5, .75])
        ax.axvspan(q25, q75, color=EVENT_COLORS[other], alpha=.05, zorder=0)
        ax.axvline(median, color=EVENT_COLORS[other], lw=1.6, ls=style, zorder=3)


def save(fig, output, name, dpi):
    path = output / name
    fig.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=.16)
    plt.close(fig)
    print(path, flush=True)


def plot_matching(events, pairs, local_pairs, output, cfg):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    bins = np.arange(0, 3.101, .1)
    for o, value in enumerate([True, False]):
        axes[0].hist(events.loc[events.reward.eq(value), 'duration_s'], bins=bins,
                     histtype='step', color=COLORS[o], lw=2, label=OUTCOMES[o])
        axes[1].hist(events.duration_s.iloc[pairs[:, o]], bins=bins,
                     histtype='step', color=COLORS[o], lw=2, label=OUTCOMES[o])
    axes[0].set(title='All first bouts', ylabel='Trials', xlabel='Bout duration (s)')
    axes[1].set(title=f'Duration matched · {len(pairs)} pairs', xlabel='Bout duration (s)')
    axes[0].legend(frameon=False)
    for choice, marker in [('left', 'o'), ('right', '^')]:
        mask = events.choice.iloc[pairs[:, 0]].eq(choice).to_numpy()
        axes[2].scatter(events.duration_s.iloc[pairs[mask, 0]], events.duration_s.iloc[pairs[mask, 1]],
                        label=f'{choice.title()} ({mask.sum()} pairs)', marker=marker, s=45, alpha=.8)
    limits = [0, max(events.duration_s.iloc[pairs.ravel()]) + .1]
    axes[2].plot(limits, limits, color='0.4', ls='--')
    axes[2].set(xlim=limits, ylim=limits, xlabel='Rewarded duration (s)', ylabel='Omission duration (s)',
                title=f'Same choice · difference ≤{1000*cfg.maximum_duration_difference_s:g} ms')
    axes[2].legend(frameon=False)
    fig.suptitle(f'December 10 · Duration overlap | within-10-minute sensitivity: {len(local_pairs)} pairs', fontsize=15)
    save(fig, output, 'duration_matching.png', cfg.dpi)


def plot_examples(rates, times, events, units, groups, output, cfg, name, alignments):
    """Raw Hz curves for the prespecified four units, with trial-bootstrap intervals."""
    fig, axes = plt.subplots(len(cfg.example_units), 2, figsize=(13, 12), sharex=True)
    rng = np.random.default_rng(cfg.seed)
    for row, unit_id in enumerate(cfg.example_units):
        unit_index = int(np.flatnonzero(units.id.eq(unit_id))[0])
        unit = units.iloc[unit_index]
        for col, (group_label, indices) in enumerate(groups):
            alignment = alignments[col]
            ax = axes[row, col]
            for o, selected in enumerate(indices):
                values = rates[selected, unit_index, alignment]
                weights = rng.multinomial(len(selected), np.full(len(selected), 1/len(selected)),
                                          size=cfg.bootstrap_samples) / len(selected)
                lo, hi = np.quantile(weights @ values, [.025, .975], axis=0)
                ax.fill_between(times, lo, hi, color=COLORS[o], alpha=.15, linewidth=0)
                ax.plot(times, values.mean(axis=0), color=COLORS[o], lw=1.8,
                        label=f'{OUTCOMES[o]} (n={len(selected)})')
            mark_boundaries(ax, events.duration_s.iloc[np.concatenate(indices)], alignment,
                            outcome_durations=[events.duration_s.iloc[x] for x in indices])
            ax.set_ylim(bottom=0)
            ax.set_xlim(float(cfg.response_start_s), float(cfg.response_stop_s))
            ax.set_ylabel('Firing rate (spikes/s)')
            ax.set_title(f'Unit {unit_id} · {unit.ccf_acronym} · {unit.label} · {unit.decoder_label.upper()}', fontsize=11)
            if row == 0:
                ax.text(.5, 1.28, group_label, ha='center', transform=ax.transAxes, fontsize=13)
                ax.legend(frameon=False, fontsize=9, loc='upper right')
            if row == len(cfg.example_units)-1:
                ax.set_xlabel(f'Time from bout {["onset", "offset"][alignment]} (s)')
        maximum = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(0, maximum)
    fig.suptitle('December 10 · Full firing responses', fontsize=18, y=.995)
    handles = [Line2D([], [], color=c, lw=2, label=l) for c,l in zip(EVENT_COLORS,['Bout onset','Bout offset'])]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.969), ncol=2, frameon=False)
    fig.text(.5, .012, 'Solid: aligned event · opposite event median: dashed reward / dotted omission (bands: IQR)\n'
             '100-ms bins; Gaussian σ = 100 ms · shading around firing curves: pointwise 95% trial-bootstrap intervals',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, top=.89, bottom=.09, hspace=.50, wspace=.20)
    save(fig, output, name, cfg.dpi)


def plot_population(means, events, groups, units, order, times, output, cfg):
    # One per-neuron normalization across both outcomes and both cohorts. No
    # outcome-specific scaling that could hide amplitude differences.
    center = means[:, :, :, 1].mean(axis=(0, 1, 3))
    scale = means[:, :, :, 1].std(axis=(0, 1, 3))
    z = np.divide(means[:, :, :, 1] - center[None,None,:,None], scale[None,None,:,None],
                  out=np.zeros_like(means[:, :, :, 1]), where=scale[None,None,:,None]>1e-10)
    fig = plt.figure(figsize=(16, 12))
    outer = fig.add_gridspec(2, 2, left=.08, right=.92, bottom=.10, top=.88, hspace=.22, wspace=.15)
    for g in range(2):
        for o in range(2):
            sub = outer[g,o].subgridspec(1, 3, width_ratios=[.018,.018,1], wspace=.025)
            for strip, labels, mapping in [(0,units.ccf_acronym,{'CP':'#ca9410','ACB':'#344e63'}),
                                           (1,units.label,{'D1':'#823899','D2':'#008b3c','Unlabeled':'#bdbdbd'})]:
                ax = fig.add_subplot(sub[0,strip])
                keys = list(mapping)
                values = np.array([keys.index(x) for x in labels.iloc[order]])
                ax.imshow(values[:,None], aspect='auto', interpolation='nearest', cmap=ListedColormap(list(mapping.values())),
                          vmin=0, vmax=len(keys)-1)
                ax.set_axis_off()
            ax = fig.add_subplot(sub[0,2])
            image = ax.imshow(z[g,o,order], aspect='auto', origin='upper', interpolation='nearest', cmap='RdBu_r',
                              vmin=-2.5,vmax=2.5,extent=(cfg.response_start_s,cfg.response_stop_s,len(order)+.5,.5))
            selected = groups[g][1][o]
            # Separate event marks by condition here, since unmatched durations differ.
            mark_boundaries(ax, events.duration_s.iloc[selected], 1)
            ax.axhline(159.5, color='0.25', lw=.7, ls=':')
            ax.set_title(f'{groups[g][0]} · {OUTCOMES[o]} · n={len(selected)}',fontsize=13)
            ax.set_yticks([1,100,159,200,318])
            ax.yaxis.tick_right()
            if o == 0:
                ax.set_ylabel('Neuron rank · same original order', labelpad=28)
            else:
                ax.set_yticklabels([])
            if g == 1:
                ax.set_xlabel('Time from bout offset (s)')
    cax=fig.add_axes([.945,.25,.012,.40])
    fig.colorbar(image,cax=cax,label='Firing-rate z-score · one scale per neuron across all four panels',extend='both')
    fig.suptitle('December 10 · Does the offset response survive duration matching?',fontsize=19,y=.98)
    fig.text(.5,.945,'318 CP/ACB units · all first bouts versus duration- and choice-matched trials',ha='center',fontsize=12)
    fig.text(.5,.915,'Strips: CP gold / ACB navy; D1 purple / D2 green / unlabeled gray',ha='center',fontsize=11)
    fig.text(.5,.035,'Purple: bout offset · green dashed: median bout onset (band: IQR) · dotted horizontal line: original lower-half boundary',ha='center',fontsize=10)
    save(fig,output,'population_unmatched_vs_matched.png',cfg.dpi)


def run(cfg):
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    source = resolve(cfg.source)
    units = pd.read_csv(resolve(cfg.units))
    row_order = pd.read_csv(source/'variance_row_order.csv')
    order = pd.Index(units.id).get_indexer(row_order.id)
    if (order < 0).any() or len(np.unique(order)) != len(units):
        raise ValueError('Original neuron order does not match population')
    original = pd.read_csv(source/'included_bouts.csv')
    events = original.sort_values('onset_s').drop_duplicates('trial_index').reset_index(drop=True)
    if (events.duration_s < -1e-8).any():
        raise ValueError('Negative bout duration')
    events['duration_s'] = events.duration_s.clip(lower=0)
    events['choice'] = events.condition.str.split('_').str[0]
    events['reward'] = events.condition.str.endswith('_reward')
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    padding = np.ceil(4*sigma/dt)*dt
    start, stop = float(cfg.response_start_s), float(cfg.response_stop_s)
    edges = np.linspace(start-padding,stop+padding,int(round((stop-start+2*padding)/dt))+1)
    centers = (edges[:-1]+edges[1:])/2
    keep = (centers >= start) & (centers < stop)
    times = centers[keep]
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        anchors = events[['onset_s','offset_s']].to_numpy()
        coverage = np.zeros_like(anchors,dtype=bool)
        for lower,upper in recording.intervals('behavior')-origin:
            coverage |= (anchors+edges[0]>=lower)&(anchors+edges[-1]<=upper)
        events.loc[~coverage.all(axis=1)].to_csv(output/'excluded_coverage.csv',index=False)
        events=events.loc[coverage.all(axis=1)].reset_index(drop=True)
        anchors=events[['onset_s','offset_s']].to_numpy()
        pairs=match_bouts(events,float(cfg.maximum_duration_difference_s))
        local_pairs=match_bouts(events,float(cfg.maximum_duration_difference_s),float(cfg.sensitivity_maximum_time_difference_s))
        print(f'{len(events)} first bouts; {len(pairs)} duration/choice pairs; {len(local_pairs)} local-time pairs',flush=True)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id,units.id)
        rates=np.empty((len(events),len(units),2,len(times)),dtype=np.float32)
        event_edges=anchors[...,None]+edges
        for u,row in enumerate(units.source_unit_row):
            spikes=recording.spikes(int(row))-origin
            if (np.diff(spikes)<0).any():
                raise ValueError('Spikes not sorted')
            counts=np.diff(np.searchsorted(spikes,event_edges,side='left'),axis=-1)
            smoothed=gaussian_filter1d(counts/dt,sigma/dt,axis=-1,mode='constant',truncate=4)
            rates[:,u]=smoothed[...,keep]
            if (u+1)%80==0 or u+1==len(units):
                print(f'Binned {u+1}/{len(units)} units',flush=True)
    if not np.isfinite(rates).all() or (rates<0).any():
        raise ValueError('Invalid rates')
    all_indices=[np.flatnonzero(events.reward),np.flatnonzero(~events.reward)]
    matched_indices=[pairs[:,0],pairs[:,1]]
    local_indices=[local_pairs[:,0],local_pairs[:,1]]
    groups=[('All first bouts',all_indices),('Duration matched',matched_indices),('Also within 10 min',local_indices)]
    means=np.stack([np.stack([rates[x].mean(axis=0,dtype=np.float64) for x in indices]) for _,indices in groups])
    pair_table(events,pairs).to_csv(output/'matched_pairs.csv',index=False)
    pair_table(events,local_pairs).to_csv(output/'matched_pairs_within_10min.csv',index=False)
    events.to_csv(output/'first_bouts.csv',index=False)
    rows=[]
    search=(times>=-.5)&(times<.5)
    for g,(label,indices) in enumerate(groups):
        for o in range(2):
            peaks,boundary=peak_timing(means[g,o,:,1][:,search],times[search])
            for u,unit in units.iterrows():
                response=means[g,o,u,1]
                rows.append(dict(cohort=label,outcome=OUTCOMES[o],unit_id=unit.id,region=unit.ccf_acronym,
                    label=unit.label,trials=len(indices[o]),offset_peak_s=peaks[u],boundary_peak=boundary[u],
                    before_offset_hz=response[(times>=-.5)&(times<0)].mean(),
                    after_offset_hz=response[(times>=0)&(times<.5)].mean()))
    metrics=pd.DataFrame(rows)
    metrics['after_minus_before_hz']=metrics.after_offset_hz-metrics.before_offset_hz
    metrics.to_csv(output/'unit_offset_metrics.csv',index=False)
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/full_responses.npz',rate_hz=rates,times_s=times,
                        unit_ids=units.id.to_numpy(),row_order=order,matched_pairs=pairs,
                        local_pairs=local_pairs,mean_rate_hz=means)
    OmegaConf.save(cfg,output/'config.yaml')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    plot_matching(events,pairs,local_pairs,output,cfg)
    plot_population(means[:2],events,groups[:2],units,order,times,output,cfg)
    plot_examples(rates,times,events,units,groups[:2],output,cfg,'units_unmatched_vs_matched.png',[1,1])
    plot_examples(rates,times,events,units,[('Matched · onset aligned',matched_indices),('Matched · offset aligned',matched_indices)],
                  output,cfg,'units_matched_onset_and_offset.png',[0,1])
    plot_examples(rates,times,events,units,groups[1:],output,cfg,'units_matching_time_sensitivity.png',[1,1])
    summary=[]
    lower_ids=set(row_order.id.iloc[len(units)//2:])
    for label,_ in groups:
        for population,ids in [('All units',set(units.id)),('Original lower half',lower_ids)]:
            data=metrics.loc[metrics.cohort.eq(label)&metrics.unit_id.isin(ids)]
            wide=data.pivot(index='unit_id',columns='outcome',values='offset_peak_s').dropna()
            reversal=(wide.Rewarded>0)&(wide.Omission<0)
            summary.append(f'{label}, {population}: {len(wide)} defined paired mean-PSTH peaks; '
                           f'mean reward {wide.Rewarded.mean()*1000:.1f} ms, omission {wide.Omission.mean()*1000:.1f} ms; '
                           f'{reversal.sum()}/{len(wide)} reward-after/omission-before; '
                           f'{(wide.Rewarded>wide.Omission).mean():.1%} reward later than omission.')
    common = metrics.pivot(index='unit_id', columns=['cohort','outcome'], values='offset_peak_s').dropna().index
    for label,_ in groups:
        data = metrics.loc[metrics.cohort.eq(label) & metrics.unit_id.isin(set(common) & lower_ids)]
        wide = data.pivot(index='unit_id', columns='outcome', values='offset_peak_s')
        summary.append(f'Fixed common lower-half cohort, {label}: n={len(wide)}; '
                       f'mean reward-minus-omission peak difference={(wide.Rewarded-wide.Omission).mean()*1000:.1f}ms; '
                       f'mean reward={wide.Rewarded.mean()*1000:.1f}ms, omission={wide.Omission.mean()*1000:.1f}ms.')
    for label,p in [('Duration matched',pairs),('Also within 10 min',local_pairs)]:
        table=pair_table(events,p)
        summary.append(f'{label}: n={len(p)}, choice={table.reward_choice.value_counts().to_dict()}, '
                       f'median durations={table.reward_duration_s.median():.4f}/{table.omission_duration_s.median():.4f}s; '
                       f'mean absolute duration difference={table.duration_difference_s.abs().mean():.4f}s; '
                       f'median absolute time difference={table.time_difference_min.abs().median():.2f}min; '
                       f'zero-duration bouts={(table[["reward_duration_s","omission_duration_s"]]<1e-8).sum().to_dict()}.')
    text='\n'.join(summary)
    (output/'results_summary.txt').write_text(text+'\n')
    (output/'methods.txt').write_text(
        'First included bout per trial only, selected before checking extended coverage; no repeated trial weighting. '
        'Both alignments require full observed window and smoothing padding. All 318 original units retained.\n'
        'One-to-one matching without replacement within choice, duration difference <=100ms. '
        'Maximum cardinality, then minimum total absolute duration difference; recording time breaks numerical ties. '
        'Sensitivity repeats matching with an additional <=10min time separation. No neural responses enter matching. '
        'Single-lick (zero-duration) bouts remain included as in the earlier peak analysis.\n'
        'Display -1.5 to +3s; 100ms bins; Gaussian sigma100ms, 400ms observed padding. No trial rolling averages. '
        'Each mean gives one vote per selected trial. Unit panels are raw Hz, no log or z-score. '
        'Pointwise bootstrap intervals resample trials 1000 times; not simultaneous confidence bands or hypothesis tests.\n'
        'Exact aligned boundary shown solid. Opposite boundary is the outcome-specific median with IQR, not an exact boundary for every trial. '
        'Population heatmaps use one mean/SD per neuron over all four displayed offset-aligned mean PSTHs. '
        'Original variance row order and anatomy/cell strips retained.\n'
        'Peak summaries are peaks of cohort-averaged PSTHs inside +/-0.5s, including boundary maxima; '
        'they differ from means of peak times in overlapping five-trial windows. No claim of significant offset locking. '
        'Matching selects unusual short reward/long omission bouts and is mostly left choice; results do not generalize to all trials. '
        'Recording time, reward probability, movement details, and latent state remain possible confounds.\n')
    print(text,flush=True)
