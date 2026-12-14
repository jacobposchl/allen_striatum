"""Same-neuron timing across neighboring trials of a fixed choice/outcome condition."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.pooled_bout_response_timing import dominant_timing

CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def baseline_relative_timing(responses, baseline, offsets):
    """Keep flat departures distinct from zero change without inventing peak times.

    States: 0 unavailable, 1 timed departure, 2 no observed change,
    3 constant nonzero departure throughout the search window. These are
    descriptive categories, not statistical tests of responsiveness.
    """
    latency, amplitude = dominant_timing(responses, baseline, offsets)
    departures = responses - np.asarray(baseline)[..., None]
    valid = np.isfinite(departures).all(axis=-1)
    flat = valid & (np.ptp(departures, axis=-1) <= 1e-10)
    unchanged = flat & (np.max(np.abs(departures), axis=-1) <= 1e-10)
    state = np.zeros(latency.shape, dtype=np.uint8)
    state[np.isfinite(latency)] = 1
    state[unchanged] = 2
    state[flat & ~unchanged] = 3
    amplitude[flat] = departures.mean(axis=-1)[flat]
    amplitude[unchanged] = 0
    return latency, amplitude, state


def positive_bin_timing(responses, baseline, offsets):
    """Strongest positive bin relative to baseline; exact ties select the first bin."""
    departures = responses - np.asarray(baseline)[..., None]
    valid = np.isfinite(departures).all(axis=-1)
    maximum = np.max(departures, axis=-1)
    positive = valid & (maximum > 1e-10)
    tied = np.isclose(departures, maximum[..., None], rtol=0, atol=1e-10)
    latency = np.where(positive, np.asarray(offsets)[tied.argmax(axis=-1)], np.nan)
    amplitude = np.where(valid, np.maximum(maximum, 0), np.nan)
    state = np.where(positive, 1, np.where(valid, 2, 0)).astype(np.uint8)
    return latency, amplitude, state


def run(cfg):
    source, reference, output = map(resolve, [cfg.source, cfg.reference, cfg.output])
    units = pd.read_csv(source / 'units.csv')
    rows = pd.read_csv(reference / 'row_order.csv').sort_values('row_rank')
    if not units.id.is_unique or set(rows.id) != set(units.id) or not rows.id.is_unique:
        raise ValueError('Reference ordering must contain exactly the source neurons')
    order = pd.Index(units.id).get_indexer(rows.id)
    events = pd.read_csv(source / 'psth_bout_events.csv')
    window = int(cfg.rolling_trials)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    metric = cfg.get('response_metric', 'absolute_departure')
    if metric not in ('absolute_departure', 'positive_bin'):
        raise ValueError(f'Unknown response metric: {metric}')
    if metric == 'positive_bin' and sigma != 0:
        raise ValueError('Positive-bin timing uses bin-averaged rates without temporal smoothing')
    timing = positive_bin_timing if metric == 'positive_bin' else baseline_relative_timing
    if window < 1 or window % 2 != 1 or dt <= 0 or sigma < 0:
        raise ValueError('Require an odd positive trial window and valid temporal settings')
    if not cfg.baseline_start_s < cfg.baseline_stop_s <= cfg.response_start_s < cfg.response_stop_s:
        raise ValueError('Baseline must precede the response search window')
    margin = np.ceil(4 * sigma / dt) * dt
    start = min(float(cfg.baseline_start_s), float(cfg.response_start_s) - margin)
    stop = float(cfg.response_stop_s) + margin
    bins = round((stop - start) / dt)
    if not np.isclose(bins * dt, stop - start):
        raise ValueError('Bin width must divide the peri-event interval')
    edges = np.linspace(start, stop, bins + 1)
    offsets = (edges[:-1] + edges[1:]) / 2
    baseline_bins = (offsets >= cfg.baseline_start_s) & (offsets < cfg.baseline_stop_s)
    response_bins = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        valid = np.zeros(len(events), dtype=bool)
        for low, high in recording.intervals('behavior') - origin:
            valid |= (events.onset_s + start >= low) & (events.onset_s + stop <= high)
        print(f'Excluded {int((~valid).sum())} bouts without full temporal support', flush=True)
        events = events.loc[valid].copy()
        if events.event_index.duplicated().any() or not set(events.condition).issubset(CONDITIONS):
            raise ValueError('Expected unique bouts with recognized conditions')
        if (events.groupby('trial_index').condition.nunique() != 1).any():
            raise ValueError('Each trial must have exactly one condition')
        trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
                  condition=('condition', 'first'), bouts=('event_index', 'size')).sort_values('onset_s').reset_index()
        event_trials = pd.Index(trials.trial_index).get_indexer(events.trial_index)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id.astype(int), units.id.astype(int))
        curves = np.empty((len(trials), len(units), bins), dtype=np.float32)
        event_edges = events.onset_s.to_numpy()[:, None] + edges
        for unit_index, source_row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(source_row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Unsorted spike train')
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            summed = np.zeros((len(trials), bins))
            np.add.at(summed, event_trials, counts)
            curves[:, unit_index] = summed / trials.bouts.to_numpy()[:, None] / dt
    trials['condition_trial'] = trials.groupby('condition').cumcount() + 1
    counts = np.array([trials.condition.eq(c).sum() for c in CONDITIONS])
    if counts.min() < window:
        raise ValueError('Too few trials for a complete window in at least one condition')
    latency = np.full((4, len(units), counts.max()), np.nan)
    amplitude = np.full_like(latency, np.nan)
    state = np.zeros(latency.shape, dtype=np.uint8)
    support = []
    half = window // 2
    for c, condition in enumerate(CONDITIONS):
        indices = np.flatnonzero(trials.condition.eq(condition))
        for rank in range(half, len(indices) - half):
            selected = indices[rank-half:rank+half+1]
            assert trials.iloc[selected].condition.eq(condition).all()
            mean = curves[selected].mean(axis=0, dtype=float)
            baseline = mean[:, baseline_bins].mean(axis=-1)
            smoothed = gaussian_filter1d(mean, sigma / dt, axis=-1) if sigma else mean
            latency[c, :, rank], amplitude[c, :, rank], state[c, :, rank] = timing(
                smoothed[:, response_bins], baseline, offsets[response_bins])
            support.append(dict(condition=condition, center_trial=rank+1,
                                first_condition_trial=rank-half+1, last_condition_trial=rank+half+1,
                                first_onset_s=trials.onset_s.iloc[selected[0]],
                                last_onset_s=trials.onset_s.iloc[selected[-1]]))
        print(f'{condition}: {len(indices)} trials; {len(indices)-2*half} full windows', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/condition_timing.npz', latency_s=latency,
                        signed_change_hz=amplitude, response_state=state, unit_ids=units.id.to_numpy(),
                        row_order=order, conditions=np.array(CONDITIONS), trial_counts=counts)
    trials.to_csv(output / 'trials.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'window_support.csv', index=False)
    rows.to_csv(output / 'row_order.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    for c, n in enumerate(counts):
        labels, totals = np.unique(state[c, :, half:n-half], return_counts=True)
        print(CONDITIONS[c], dict(zip(labels.tolist(), totals.tolist())), flush=True)
    if metric == 'positive_bin':
        from src.experiments.tuning.positive_bout_response_plot import plot_positive_response
        plot_positive_response(cfg, latency[:, order], amplitude[:, order], counts, output)
    else:
        plot(cfg, latency[:, order], state[:, order], counts, output)


def plot(cfg, latency, state, counts, output):
    plt.rcParams.update({'font.size': 14, 'axes.titlesize': 18})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('white')
    half = int(cfg.rolling_trials) // 2
    category_cmap = ListedColormap(['white', '#111111'])
    category_cmap.set_bad((0, 0, 0, 0))
    for c, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        first, stop = half, counts[c] - half
        extent = [first+.5, stop+.5, latency.shape[1]+.5, .5]
        image = ax.imshow(latency[c, :, first:stop], aspect='auto', interpolation='nearest',
                          cmap=cmap, vmin=cfg.response_start_s, vmax=cfg.response_stop_s,
                          extent=extent)
        categories = np.ma.masked_where(state[c, :, first:stop] < 2,
                                         state[c, :, first:stop].astype(float) - 2)
        ax.imshow(categories, aspect='auto', interpolation='nearest', cmap=category_cmap,
                  vmin=0, vmax=1, extent=extent)
        ax.set(title=condition.replace('_', ' · ').upper(), yticks=[])
        ticks = np.r_[first+1, np.arange(25, stop+1, 25)]
        ax.set_xticks(ticks)
    fig.subplots_adjust(left=.07, right=.86, bottom=.12, top=.83, hspace=.22, wspace=.13)
    fig.suptitle('Lick-relative response timing within trial types', fontsize=25, y=.97)
    fig.text(.465, .915, '5-trial average · Same neuron ordering in each panel · Baseline −2 to −0.5 s',
             ha='center', fontsize=14)
    fig.supylabel('Neurons', x=.018, y=.475, fontsize=21)
    fig.supxlabel('Trials – chronological', x=.465, y=.035, fontsize=20)
    cax = fig.add_axes([.9, .25, .018, .48])
    bar = fig.colorbar(image, cax=cax, ticks=np.arange(-.5, 3.01, .5))
    bar.set_label('Time of largest ΔFR from baseline', fontsize=17, labelpad=12)
    path = output / 'condition_bout_response_timing.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
