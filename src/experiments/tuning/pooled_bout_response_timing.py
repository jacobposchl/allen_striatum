"""Dominant increase/decrease timing in equal-trial-weight pooled bout responses."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials


def dominant_timing(responses, baseline, offsets):
    """Time and signed amplitude of the largest absolute departure from baseline.

    Flat responses have no timing. For tied extrema use the midpoint of the
    longest contiguous plateau; equal-length ties resolve to the earlier one.
    """
    departures = responses - np.asarray(baseline)[..., None]
    latency = np.full(responses.shape[:-1], np.nan)
    amplitude = np.full_like(latency, np.nan)
    for index in np.ndindex(latency.shape):
        curve = departures[index]
        if not np.isfinite(curve).all() or np.ptp(curve) <= 1e-10:
            continue
        largest = abs(curve).max()
        tied = np.flatnonzero(np.isclose(abs(curve), largest, rtol=0, atol=1e-10))
        # Separate opposite-sign extrema even if adjacent and equal in magnitude.
        breaks = (np.diff(tied) > 1) | (np.diff(np.sign(curve[tied])) != 0)
        plateaus = np.split(tied, np.flatnonzero(breaks) + 1)
        plateau = max(plateaus, key=len)
        latency[index] = (offsets[plateau[0]] + offsets[plateau[-1]]) / 2
        amplitude[index] = curve[plateau].mean()
    return latency, amplitude


def plot(cfg, units, order, latency, support, trials, end_s, speed_times, normalized_speed):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_axes([.15, .18, .69, .54])
    lower, upper = float(cfg.response_start_s), float(cfg.response_stop_s)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e9e9e9')
    norm = Normalize(vmin=lower, vmax=upper)
    image = ax.imshow(latency[order], extent=[0, end_s / 60, len(units), 0],
                      aspect='auto', interpolation='nearest', cmap=cmap, norm=norm)
    ax.set(xlabel='Recording time (min)', ylabel=f'Units ordered by response timing in the first {float(cfg.ordering_window_s) / 60:g} min',
           xticks=np.arange(0, end_s / 60, 10), yticks=[])
    ax.yaxis.labelpad = 56
    region_names, region_colors = ['CP', 'ACB'], ['#c99419', '#334b62']
    label_names, label_colors = ['D1', 'D2', 'Unlabeled'], ['#7b3294', '#008837', '#bdbdbd']
    for x, field, names, colors in [(.108, 'ccf_acronym', region_names, region_colors),
                                    (.126, 'label', label_names, label_colors)]:
        codes = units.iloc[order][field].map({name: i for i, name in enumerate(names)})
        if codes.isna().any():
            raise ValueError(f'Unrecognized annotation: {field}')
        strip = fig.add_axes([x, .18, .012, .54])
        strip.imshow(codes.to_numpy()[:, None], aspect='auto', interpolation='nearest',
                     cmap=ListedColormap(colors), vmin=-.5, vmax=len(names) - .5)
        strip.set_axis_off()
    outcome_names = ['Reward', 'Omission']
    outcome_colors = ['#29964a', '#e88b25']
    for side, y in [('left', .761), ('right', .737)]:
        top = fig.add_axes([.15, y, .69, .019], sharex=ax)
        for outcome, color in zip(['reward', 'omission'], outcome_colors):
            selected = trials.loc[trials.condition.eq(f'{side}_{outcome}')]
            top.vlines(selected.goCue_start_time / 60, 0, 1, color=color, lw=1.15)
        top.set(xlim=(0, end_s / 60), ylim=(0, 1))
        top.set_axis_off()
        fig.text(.14, y + .0095, side.title(), ha='right', va='center', fontsize=10)
    fig.text(.15, .788, 'Trial choice / outcome · each mark is a trial cue', fontsize=10, color='#444444')
    speed_axis = fig.add_axes([.15, .808, .69, .038], sharex=ax)
    speed_axis.plot(speed_times / 60, normalized_speed, color='#333333', lw=.65)
    speed_axis.set(ylim=(-.03, 1.03), yticks=[0, 1], xlim=(0, end_s / 60))
    speed_axis.tick_params(axis='x', bottom=False, labelbottom=False)
    speed_axis.tick_params(axis='y', labelsize=8, length=2, pad=3)
    speed_axis.spines['bottom'].set_visible(False)
    fig.text(.112, .827, 'Running\nspeed', ha='right', va='center', fontsize=9)
    color_axis = fig.add_axes([.88, .26, .017, .43])
    ticks = np.unique(np.r_[lower, np.arange(np.ceil(lower * 2) / 2, upper, .5), upper])
    colorbar = fig.colorbar(image, cax=color_axis, ticks=ticks)
    colorbar.ax.set_yticklabels([f'{value:g}' for value in ticks])
    colorbar.set_label('Time of strongest firing change from bout onset (s)', labelpad=13)
    colorbar.ax.set_title('Later ↑\nEarlier ↓', fontsize=10, pad=12)
    fig.suptitle('Lick-relative response timing across the recording', x=.49, y=.97, fontsize=20)
    fig.text(.49, .932, f'December 10 · {len(units)} CP/ACB units · All choice/outcome pairs pooled',
             ha='center', fontsize=12, color='#444444')
    legend_trials = fig.legend(handles=[Patch(facecolor=c, label=n)
                                        for n, c in zip(outcome_names, outcome_colors)],
                               bbox_to_anchor=(.49, .915), loc='upper center', ncol=2, frameon=False)
    fig.add_artist(legend_trials)
    fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in
                        zip(region_names + label_names, region_colors + label_colors)],
               bbox_to_anchor=(.49, .878), loc='upper center', ncol=5, frameon=False,
               handlelength=1.2)
    path = resolve(cfg.output) / 'pooled_bout_response_timing.png'
    fig.savefig(path, dpi=220, facecolor='white', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    return path


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    units = pd.read_csv(source / 'units.csv')
    events = pd.read_csv(source / 'psth_bout_events.csv')
    if events.empty or events.event_index.duplicated().any():
        raise ValueError('Expected nonempty, unique bout events')
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    if min(dt, float(cfg.window_s), float(cfg.step_s), int(cfg.minimum_trials)) <= 0 or sigma < 0:
        raise ValueError('Invalid bin, window, support, or smoothing settings')
    if float(cfg.speed_bin_s) <= 0:
        raise ValueError('Speed bin size must be positive')
    if float(cfg.ordering_window_s) <= 0:
        raise ValueError('Ordering window must be positive')
    if not cfg.baseline_start_s < cfg.baseline_stop_s <= cfg.response_start_s < cfg.response_stop_s:
        raise ValueError('Baseline must precede the response search window')
    margin = np.ceil(4 * sigma / dt) * dt
    start = min(float(cfg.baseline_start_s), float(cfg.response_start_s) - margin)
    stop = float(cfg.response_stop_s) + margin
    bins = int(round((stop - start) / dt))
    if not np.isclose(bins * dt, stop - start):
        raise ValueError('Bin width must divide the response interval')
    edges = np.linspace(start, stop, bins + 1)
    offsets = (edges[:-1] + edges[1:]) / 2
    baseline_bins = (offsets >= cfg.baseline_start_s) & (offsets < cfg.baseline_stop_s)
    response_bins = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        speed_times, speed_values = recording.signal('speed', domain='behavior')
        speed_times = np.asarray(speed_times, float) - origin
        speed_values = np.abs(np.asarray(speed_values, float).reshape(-1))
        valid = np.zeros(len(events), bool)
        for lower, upper in bounds:
            valid |= (events.onset_s + start >= lower) & (events.onset_s + stop <= upper)
        print(f'Excluded {int((~valid).sum())} bouts without complete baseline/response support', flush=True)
        events = events.loc[valid].copy()
        trials, _ = audit_trials(recording)
        trials = trials.loc[trials.usable & trials.animal_response.isin([0, 1])].copy()
        trials['condition'] = [f'{"left" if side == 0 else "right"}_{"reward" if reward else "omission"}'
                               for side, reward in zip(trials.animal_response, trials.rewarded)]
        np.testing.assert_array_equal(trials.loc[events.trial_index].condition, events.condition)
        trial_table = events.groupby('trial_index').onset_s.min().sort_values().reset_index()
        trial_lookup = pd.Series(trial_table.index, index=trial_table.trial_index)
        event_trials = trial_lookup.loc[events.trial_index].to_numpy()
        counts_per_trial = np.bincount(event_trials)
        early_events = (events.onset_s >= 0) & (events.onset_s < float(cfg.ordering_window_s))
        early_counts = np.bincount(event_trials[early_events], minlength=len(trial_table))
        early_trials = early_counts > 0
        if early_trials.sum() < int(cfg.minimum_trials):
            raise ValueError('Insufficient trials in the requested early ordering period')
        early_mean = np.empty((len(units), bins), dtype=float)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id.astype(int), units.id.astype(int))
        curves = np.empty((len(trial_table), len(units), bins), np.float32)
        print(f'Computing pooled responses: {len(units)} units, {len(trial_table)} trials, {len(events)} bouts', flush=True)
        event_edges = events.onset_s.to_numpy()[:, None] + edges
        for unit_index, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Unsorted spike train')
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            summed = np.zeros((len(trial_table), bins))
            np.add.at(summed, event_trials, counts)
            curves[:, unit_index] = summed / counts_per_trial[:, None] / dt
            # Select bouts before averaging, so a later bout from an early trial
            # cannot influence the reference ordering.
            early_summed = np.zeros_like(summed)
            np.add.at(early_summed, event_trials[early_events], counts[early_events])
            early_mean[unit_index] = (early_summed[early_trials]
                                     / early_counts[early_trials, None] / dt).mean(axis=0)
    step = float(cfg.step_s)
    end_s = np.ceil(max(trials.stop_time.max(), events.onset_s.max()) / step) * step
    speed_edges = np.r_[np.arange(0, end_s, float(cfg.speed_bin_s)), end_s]
    valid_speed = np.isfinite(speed_values) & (speed_times >= 0) & (speed_times < end_s)
    speed_samples = np.histogram(speed_times[valid_speed], bins=speed_edges)[0]
    speed_sums = np.histogram(speed_times[valid_speed], bins=speed_edges,
                              weights=speed_values[valid_speed])[0]
    mean_speed = np.divide(speed_sums, speed_samples, out=np.full_like(speed_sums, np.nan),
                           where=speed_samples > 0)
    if not np.isfinite(mean_speed).any():
        raise ValueError('No running-speed samples in the plotted recording interval')
    speed_min, speed_max = np.nanmin(mean_speed), np.nanmax(mean_speed)
    normalized_speed = ((mean_speed - speed_min) / (speed_max - speed_min)
                        if speed_max > speed_min else np.where(np.isfinite(mean_speed), 0., np.nan))
    speed_centers = (speed_edges[:-1] + speed_edges[1:]) / 2
    centers = np.arange(step / 2, end_s, step)
    times = trial_table.onset_s.to_numpy()
    latency = np.full((len(units), len(centers)), np.nan)
    amplitude = np.full_like(latency, np.nan)
    support, selections = [], []
    local_responses = np.full((len(centers), len(units), response_bins.sum()), np.nan, np.float32)
    local_baselines = np.full((len(centers), len(units)), np.nan)
    for window, center in enumerate(centers):
        selected = np.flatnonzero(abs(times - center) <= float(cfg.window_s) / 2)
        support.append(dict(window=window, center_min=center / 60, trials=len(selected),
                            first_trial_min=times[selected].min() / 60 if len(selected) else np.nan,
                            last_trial_min=times[selected].max() / 60 if len(selected) else np.nan))
        if len(selected) < cfg.minimum_trials:
            continue
        for i in selected:
            selections.append(dict(window=window, trial_index=int(trial_table.trial_index.iloc[i])))
        mean = curves[selected].mean(axis=0, dtype=float)
        baseline = mean[:, baseline_bins].mean(axis=-1)
        smoothed = gaussian_filter1d(mean, sigma / dt, axis=-1) if sigma else mean
        response = smoothed[:, response_bins]
        latency[:, window], amplitude[:, window] = dominant_timing(response, baseline, offsets[response_bins])
        local_responses[window], local_baselines[window] = response, baseline
    mean = early_mean
    smoothed = gaussian_filter1d(mean, sigma / dt, axis=-1) if sigma else mean
    early_latency, early_amplitude = dominant_timing(smoothed[:, response_bins],
                                                        mean[:, baseline_bins].mean(axis=-1), offsets[response_bins])
    order = np.argsort(early_latency, kind='stable')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/pooled_timing.npz', latency_s=latency, signed_change_hz=amplitude,
                        centers_s=centers, row_order=order, offsets_s=offsets[response_bins],
                        response_hz=local_responses, baseline_hz=local_baselines,
                        early_response_hz=smoothed[:, response_bins], early_latency_s=early_latency,
                        early_baseline_hz=mean[:, baseline_bins].mean(axis=-1),
                        ordering_trial_ids=trial_table.trial_index.to_numpy()[early_trials],
                        ordering_bout_onsets_s=events.loc[early_events, 'onset_s'].to_numpy(),
                        speed_times_s=speed_centers, speed_mean_cm_s=mean_speed,
                        speed_normalized=normalized_speed, speed_sample_count=speed_samples)
    rows = units.iloc[order][['id', 'source_unit_row', 'ccf_acronym', 'label']].copy()
    rows.insert(0, 'row_rank', np.arange(1, len(units) + 1))
    rows['early_latency_s'] = early_latency[order]
    rows['early_signed_change_hz'] = early_amplitude[order]
    rows.to_csv(output / 'row_order.csv', index=False)
    support = pd.DataFrame(support)
    support.to_csv(output / 'window_support.csv', index=False)
    pd.DataFrame(selections).to_csv(output / 'window_trials.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(f'{len(centers)} windows; trials/window {support.trials.min()}–{support.trials.max()}; '
          f'{np.isfinite(latency).mean():.1%} defined; '
          f'{(amplitude[np.isfinite(amplitude)] < 0).mean():.1%} dominant decreases', flush=True)
    print(f'Ordering: first {float(cfg.ordering_window_s) / 60:g} min, {early_trials.sum()} trials; '
          f'{np.isfinite(early_latency).sum()} defined unit timings; undefined units sorted last', flush=True)
    print(plot(cfg, units, order, latency, support, trials, end_s, speed_centers, normalized_speed))
