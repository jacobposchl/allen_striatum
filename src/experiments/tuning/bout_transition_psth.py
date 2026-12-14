"""Compare offset-aligned population PSTHs across two disjoint trial groups."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.bout_event_correlations import average_bouts
from src.experiments.tuning.bout_event_peak_timing import peak_timing


def run(config):
    cfg = OmegaConf.load(config)
    root = resolve(cfg.output)
    output = root / 'left_reward_offset_transition_trial_63'
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(resolve(cfg.source) / 'units.csv')
    trials = pd.read_csv(root / 'trials.csv')
    trials = trials.loc[trials.condition.eq('left_reward') & trials.condition_trial.between(56, 65)].copy()
    np.testing.assert_array_equal(trials.condition_trial, np.arange(56, 66))
    events = pd.read_csv(root / 'included_bouts.csv')
    events = events.loc[events.trial_index.isin(trials.trial_index)].copy()
    event_trials = pd.Index(trials.trial_index).get_indexer(events.trial_index)
    np.testing.assert_array_equal(np.bincount(event_trials, minlength=10), trials.bouts)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    start, stop = -1., 3.
    padding = np.ceil(4 * sigma / dt) * dt
    bins = int(round((stop-start+2*padding)/dt))
    edges = np.linspace(start-padding, stop+padding, bins+1)
    centers = (edges[:-1]+edges[1:])/2
    keep = (centers >= start) & (centers < stop)
    times = centers[keep]
    trial_rates = np.empty((10, len(units), keep.sum()), dtype=np.float32)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        anchors = events.offset_s.to_numpy()
        coverage = np.zeros(len(events), bool)
        for lower, upper in bounds:
            coverage |= (anchors+edges[0] >= lower) & (anchors+edges[-1] <= upper)
        if not coverage.all():
            raise ValueError('A selected bout lacks coverage of the extended response window')
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id, units.id)
        event_edges = anchors[:, None] + edges
        for u, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            rates = gaussian_filter1d(counts/dt, sigma/dt, axis=1, mode='constant', truncate=4)
            trial_rates[:, u] = average_bouts(rates[:, keep], event_trials, trials.bouts.to_numpy())
    means = np.stack([trial_rates[:5].mean(axis=0, dtype=np.float64), trial_rates[5:].mean(axis=0, dtype=np.float64)])
    search = (times >= -.5) & (times < .5)
    peaks, boundary = peak_timing(means[..., search], times[search])
    with np.load(root / 'cache/peak_timing.npz') as cache:
        np.testing.assert_array_equal(cache['unit_ids'], units.id)
        c = cache['conditions'].tolist().index('left_reward')
        np.testing.assert_allclose(peaks, cache['latency_s'][c, :, [57, 62], 1], atol=1e-7)
        old_curves = np.stack([cache['local_rate_hz'][c, :, t, 1] for t in [57, 62]])
        np.testing.assert_allclose(means[..., search], old_curves, atol=2e-5, rtol=2e-6)
    shift = peaks[0]-peaks[1]
    comparable = np.isfinite(shift)
    highlighted = comparable & (peaks[0]>0) & (peaks[1]<0) & (shift >= .2-1e-7)
    order = np.argsort(np.where(comparable, -shift, np.inf), kind='stable')
    prior_order = output / 'psth_neuron_order.csv'
    if prior_order.exists():
        previous = pd.read_csv(prior_order)
        if len(previous) != len(units) or set(previous.id) != set(units.id):
            raise ValueError('Previous figure population does not match')
        order = pd.Index(units.id).get_indexer(previous.id)
        np.testing.assert_array_equal(highlighted[order], previous.highlighted_crossing)
        np.testing.assert_allclose(shift[order], previous.earlier_shift_s, atol=1e-7)
    if not np.isfinite(means).all() or (means < 0).any():
        raise ValueError('Expected finite, nonnegative firing rates')
    mean_rate = means.mean(axis=(0, 2))
    included = mean_rate >= .5
    if not included.any():
        raise ValueError('No neurons meet the 0.5 spikes/s threshold')
    # Log1p retains true zero firing without a floor or pseudocount in the data.
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=float(means[:, included].max()))
    rows = units.copy()
    rows['before_peak_s'], rows['during_peak_s'] = peaks
    rows['earlier_shift_s'] = shift
    rows['highlighted_crossing'] = highlighted
    rows['before_boundary'], rows['during_boundary'] = boundary
    rows['comparable'] = comparable
    rows['mean_rate_hz'] = mean_rate
    rows['included_in_figure'] = included
    rows = rows.iloc[order].copy()
    ranks = rows.included_in_figure.cumsum().where(rows.included_in_figure).astype('Int64')
    rows.insert(0, 'display_rank', ranks)
    rows.to_csv(output/'psth_neuron_order.csv', index=False)
    order = order[included[order]]
    (output/'cache').mkdir(exist_ok=True)
    np.savez_compressed(output/'cache/before_during_offset_psth.npz',
                        trial_rates_hz=trial_rates, mean_rate_hz=means,
                        times_s=times, unit_ids=units.id.to_numpy(), trial_indices=trials.trial_index.to_numpy(),
                        order=order, peak_times_s=peaks, highlighted=highlighted,
                        included=included, mean_rate_hz_for_filter=mean_rate)
    count = len(order)
    fig = plt.figure(figsize=(13.5, 10))
    grid = fig.add_gridspec(1, 5, width_ratios=[.018, 1, .055, .018, 1],
                          left=.08, right=.96, top=.86, bottom=.16, wspace=.045)
    axes=[]
    for p, (strip_col, main_col) in enumerate([(0,1), (3,4)]):
        strip = fig.add_subplot(grid[0, strip_col])
        strip.imshow(highlighted[order, None], cmap=ListedColormap(['#eeeeee', '#e5a400']),
                     vmin=0, vmax=1, aspect='auto', interpolation='nearest', extent=(0,1,count+.5,.5))
        strip.set_axis_off()
        ax = fig.add_subplot(grid[0, main_col]); axes.append(ax)
        img = ax.imshow(means[p, order], cmap='magma', norm=norm,
                        aspect='auto', interpolation='nearest', extent=(start,stop,count+.5,.5))
        ax.axvline(0, color='#eeeeee', linestyle=':', linewidth=1.2)
        ax.set_xticks(np.arange(-1,3.01,.5))
        ax.set_yticks(sorted(set([1, *range(50, count, 50), count])) if p==0 else [])
        ax.set_title(['Before · left-reward trials 56–60','During · left-reward trials 61–65'][p], fontsize=14, pad=12)
        if p==0:
            ax.tick_params(axis='y', pad=18)
            ax.set_ylabel('Neuron rank · largest earlier peak shift first', fontsize=12)
    fig.supxlabel('Time from lick-bout offset (s)', y=.105, fontsize=13)
    cax=fig.add_axes([.34,.053,.36,.018])
    ticks = [x for x in [0, 1, 5, 10, 25, 50, 100, 200] if x <= norm.vmax]
    fig.colorbar(img,cax=cax,orientation='horizontal',ticks=ticks,
                 label='Firing rate (spikes/s) · log(1 + rate) color scale')
    fig.suptitle('December 10 · Before and during the offset-timing shift',fontsize=18,y=.965)
    fig.legend(handles=[Patch(color='#e5a400', label=f'After → before offset, ≥200-ms shift ({highlighted[order].sum()} neurons)')],
               loc='upper center',bbox_to_anchor=(.5,.935),frameon=False,fontsize=11)
    path=output/'before_during_offset_psth.png'
    fig.savefig(path,dpi=180)
    plt.close(fig)
    (output/'psth_methods.txt').write_text(
        'Left-reward condition-trial ranks 56-60 versus61-65; actual bout-offset alignment.\n'
        '100ms bins; Gaussian sigma100ms with400ms observed padding; display -1 to+3s. '
        'Average bouts within trial, then average five trials equally.\n'
        'Raw mean firing rate in spikes/s; no row normalization. Shared log1p color scale across both panels, '
        'from zero to the global maximum, without clipping. Log1p maps zero to zero.\n'
        'Order by before peak minus during peak, descending, using original +/-0.5s search. '
        'Rows with undefined peaks in either group follow all comparable rows. '
        'Gold strip marks positive-to-negative crossings of at least200ms. '
        'Dotted vertical line marks bout offset (zero); no peak markers. '
        'Only neurons averaging at least0.5 spikes/s across both five-trial groups and all displayed bins are included. '
        'The mean uses the smoothed raw firing rates; one common mask preserves matched rows in both panels. '
        'Highlighted neurons are selected using these same trials, so their group difference is descriptive.\n'
        'Validated extended PSTHs against cached curves within the original search interval and matched all selected peaks.\n')
    print(f'{count}/{len(units)} neurons retained; {(~included).sum()} removed below0.5 spikes/s; '
          f'{highlighted[order].sum()} highlighted; '
          f'{len(events)} bouts across10 trials.\n{path}', flush=True)
