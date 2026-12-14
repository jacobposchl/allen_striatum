"""Equal-trial-weight Pearson associations with actual onset/offset event signals."""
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

CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def average_bouts(values, event_trials, bouts_per_trial):
    """Reduce bout statistics to trials before averaging across trials."""
    summed = np.zeros((len(bouts_per_trial),) + values.shape[1:], dtype=float)
    np.add.at(summed, event_trials, values)
    denominator = bouts_per_trial.reshape((-1,) + (1,) * (values.ndim - 1))
    return summed / denominator


def rolling_correlations(rate_mean, rate_second, cross_mean, event_mean, event_second,
                         window_trials, minimum_trials):
    """Pearson r from sufficient moments; event channels are onset and offset.

    Inputs retain the trial axis. Rate moments have shape (trials, units),
    event moments (trials, 2), and cross moments (trials, units, 2).
    Even windows have one extra preceding trial. Constant signals yield NaN.
    """
    count, units = rate_mean.shape
    result = np.full((units, count, 2), np.nan)
    bounds = []
    before = window_trials // 2
    after = window_trials - before - 1
    for rank in range(count):
        lower, upper = max(0, rank - before), min(count, rank + after + 1)
        bounds.append((lower, upper))
        if upper - lower < minimum_trials:
            continue
        y = rate_mean[lower:upper].mean(axis=0)
        x = event_mean[lower:upper].mean(axis=0)
        var_y = np.maximum(rate_second[lower:upper].mean(axis=0) - y ** 2, 0)
        var_x = np.maximum(event_second[lower:upper].mean(axis=0) - x ** 2, 0)
        covariance = cross_mean[lower:upper].mean(axis=0) - y[:, None] * x
        denominator = np.sqrt(var_y[:, None] * var_x)
        np.divide(covariance, denominator, out=result[:, rank],
                  where=(var_y[:, None] > 1e-12) & (var_x > 1e-12))
    if np.any(abs(result[np.isfinite(result)]) > 1 + 1e-8):
        raise ValueError('Correlation outside [-1, 1]')
    return np.clip(result, -1, 1), bounds


def event_signals(sample_times, event_times, sigma):
    """Gaussian event proximity, including every actual event in each snippet."""
    result = np.zeros_like(sample_times)
    for index, times in enumerate(sample_times):
        lower, upper = np.searchsorted(event_times, [times[0] - 4 * sigma, times[-1] + 4 * sigma])
        distance = (times[:, None] - event_times[lower:upper]) / sigma
        result[index] = np.where(abs(distance) <= 4, np.exp(-.5 * distance ** 2), 0).sum(axis=1)
    return result


def plot(cfg, units, order, correlations, trial_counts, color_limit, event_index, measure='correlation',
         reward_probabilities=None):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(17, 13))
    grid = fig.add_gridspec(2, 2, left=.08, right=.94, bottom=.17, top=.80 if reward_probabilities is not None else .84,
                           wspace=.22, hspace=.24)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#cccccc')
    norm = Normalize(-color_limit, color_limit)
    regions = ['CP', 'ACB']
    region_colors = ['#c99419', '#334b62']
    labels = ['D1', 'D2', 'Unlabeled']
    label_colors = ['#7b3294', '#008837', '#bdbdbd']
    if reward_probabilities is not None:
        probability_levels = np.unique(np.concatenate([reward_probabilities[c] for c in CONDITIONS]))
        if not np.isfinite(probability_levels).all() or np.any((probability_levels < 0) | (probability_levels > 1)):
            raise ValueError('Reward probabilities must be finite and between zero and one')
        probability_colors = plt.get_cmap('viridis')(probability_levels)
    for index, condition in enumerate(CONDITIONS):
        row, column = divmod(index, 2)
        if reward_probabilities is None:
            inner = grid[row, column].subgridspec(1, 3, width_ratios=[.018, .018, 1], wspace=.025)
        else:
            inner = grid[row, column].subgridspec(2, 3, width_ratios=[.018, .018, 1],
                                                 height_ratios=[1, .04], wspace=.025, hspace=.035)
        n = int(trial_counts[index])
        for position, field, names, colors in [(0, 'ccf_acronym', regions, region_colors),
                                               (1, 'label', labels, label_colors)]:
            strip = fig.add_subplot(inner[0, position])
            codes = units.iloc[order][field].map(dict(zip(names, range(len(names)))))
            if codes.isna().any():
                raise ValueError(f'Unrecognized metadata in {field}')
            strip.imshow(codes.to_numpy()[:, None], aspect='auto', origin='upper',
                         interpolation='nearest', cmap=ListedColormap(colors),
                         vmin=-.5, vmax=len(names) - .5)
            strip.set_axis_off()
        ax = fig.add_subplot(inner[0, 2])
        image = ax.imshow(correlations[index, order, :n, event_index], origin='upper',
                          aspect='auto', interpolation='nearest', cmap=cmap, norm=norm,
                          extent=[.5, n + .5, len(units) + .5, .5])
        ticks = np.unique(np.r_[1, np.arange(25, n, 25), n])
        if len(ticks) > 2 and ticks[-1] - ticks[-2] < 10:
            ticks = np.delete(ticks, -2)
        ax.set(title=condition.replace('_', ' · ').title(), xticks=ticks,
               yticks=[1, 100, 200, len(units)])
        ax.yaxis.tick_right()
        ax.tick_params(labelsize=10)
        if reward_probabilities is not None:
            probabilities = np.asarray(reward_probabilities[condition])
            if probabilities.shape != (n,):
                raise ValueError(f'Reward probabilities do not match {condition} trial columns')
            probability_ax = fig.add_subplot(inner[1, 2], sharex=ax)
            codes = np.searchsorted(probability_levels, probabilities)
            probability_ax.imshow(codes[None], aspect='auto', interpolation='nearest',
                                  cmap=ListedColormap(probability_colors),
                                  vmin=-.5, vmax=len(probability_levels)-.5,
                                  extent=[.5, n+.5, 0, 1])
            probability_ax.set(yticks=[], xticks=ticks)
            probability_ax.tick_params(labelsize=10)
            probability_ax.spines[:].set_visible(False)
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
    event_name = ['Onset', 'Offset'][event_index]
    if measure == 'peak_time_z':
        title = f'December 10 · Changes in peak firing time relative to bout {event_name.lower()}'
        detail = 'Ordered by initial onset peak'
        color_label = 'Peak timing (within-row z-score) · earlier ← 0 → later than row mean'
        footer = 'White: row mean, including constant timing. Gray: timing unavailable. Colors show relative changes, not seconds.'
        filename = f'bout_{event_name.lower()}_peak_timing_row_z_{cfg.rolling_trials}trials.png'
    elif measure in ('peak_time', 'peak_time_variance', 'peak_time_dv'):
        title = f'December 10 · Peak firing time relative to bout {event_name.lower()}'
        detail = 'Peak within −0.5 to +0.5 s'
        color_label = f'Peak firing time relative to {event_name.lower()} (s) · before ← 0 → after'
        footer = 'Gray: no unique peak. Edge values may indicate a maximum beyond the search window.'
        filename = f'bout_{event_name.lower()}_peak_timing_{cfg.rolling_trials}trials.png'
        if measure == 'peak_time_variance':
            detail = 'Most variable peak timing first · shared order'
            filename = f'bout_{event_name.lower()}_peak_timing_variance_order_{cfg.rolling_trials}trials.png'
        elif measure == 'peak_time_dv':
            detail = 'Dorsal → ventral · shared anatomical order'
            filename = f'bout_{event_name.lower()}_peak_timing_dorsoventral_order_{cfg.rolling_trials}trials.png'
    else:
        title = f'December 10 · Lick-bout {event_name.lower()} association'
        detail = 'Zero-lag correlation'
        color_label = f'{event_name} association (Pearson r) · lower firing ← 0 → higher firing near event'
        footer = 'Gray: undefined correlation (no firing variation). Adjacent windows overlap; edges use fewer trials.'
        filename = f'bout_{event_name.lower()}_correlations_{cfg.rolling_trials}trials.png'
    fig.suptitle(title, fontsize=22, y=.98)
    fig.text(.51, .935, f'{len(units)} CP/ACB units · Rolling {cfg.rolling_trials}-trial windows · {detail}',
             ha='center', fontsize=12)
    fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in
                        zip(regions + labels, region_colors + label_colors)],
               loc='upper center', bbox_to_anchor=(.51, .91), ncol=5, frameon=False)
    if reward_probabilities is not None:
        fig.legend(handles=[Patch(facecolor=color, label=f'{value:g}')
                            for value, color in zip(probability_levels, probability_colors)],
                   title='Reward probability · chosen side',
                   loc='upper center', bbox_to_anchor=(.51, .87), ncol=len(probability_levels),
                   frameon=False, fontsize=10, title_fontsize=11)
    fig.supxlabel('Trial within condition (first → last)', x=.51, y=.12, fontsize=13)
    row_label = ('Neuron rank · initial onset peak order' if measure == 'peak_time_z'
                 else 'Neuron rank · same order in all panels')
    if measure == 'peak_time_variance':
        row_label = 'Neuron rank · highest → lowest timing variance'
    elif measure == 'peak_time_dv':
        row_label = 'Neuron rank · dorsal → ventral'
    fig.supylabel(row_label, x=.025, y=.50, fontsize=13)
    cax = fig.add_axes([.28, .063, .46, .015])
    colorbar = fig.colorbar(image, cax=cax, orientation='horizontal',
                           extend='both' if measure == 'peak_time_z' else 'neither',
                           ticks=np.linspace(-color_limit, color_limit, 5))
    colorbar.set_label(color_label)
    fig.text(.51, .015, footer,
             ha='center', fontsize=10, color='#555555')
    path = resolve(cfg.output) / filename
    fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.15)
    plt.close(fig)
    return path


def run(cfg):
    output, source = resolve(cfg.output), resolve(cfg.source)
    units = pd.read_csv(source / 'units.csv')
    events = pd.read_csv(source / 'psth_bout_events.csv')
    previous_order = pd.read_csv(resolve(cfg.row_order))
    if units.id.duplicated().any() or set(units.id) != set(previous_order.id):
        raise ValueError('Population and established neuron order must match exactly')
    order = pd.Index(units.id).get_indexer(previous_order.id)
    dt, sigma = float(cfg.bin_size_s), float(cfg.smooth_sigma_s)
    event_sigma = float(cfg.event_sigma_s)
    if min(dt, sigma, event_sigma, int(cfg.rolling_trials), int(cfg.minimum_trials)) <= 0:
        raise ValueError('Bins, smoothing, and window counts must be positive')
    if cfg.minimum_trials > cfg.rolling_trials or cfg.response_stop_s <= cfg.response_start_s:
        raise ValueError('Invalid response or trial window')
    gap = float(OmegaConf.load(source / 'config.yaml').bout_gap_s)
    margin = np.ceil(4 * sigma / dt) * dt
    start, stop = float(cfg.response_start_s) - margin, float(cfg.response_stop_s) + margin
    bins = int(round((stop - start) / dt))
    if not np.isclose(bins * dt, stop - start):
        raise ValueError('Bin width must divide the padded interval')
    edges = np.linspace(start, stop, bins + 1)
    offsets = (edges[:-1] + edges[1:]) / 2
    response = (offsets >= cfg.response_start_s) & (offsets < cfg.response_stop_s)
    with Recording(cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
        ends = np.r_[starts[1:] - 1, len(contacts) - 1]
        onsets, endings = contacts[starts], contacts[ends]
        indices = np.clip(np.searchsorted(onsets, events.onset_s), 0, len(onsets) - 1)
        previous = np.maximum(indices - 1, 0)
        indices = np.where(abs(onsets[previous] - events.onset_s.to_numpy()) <
                           abs(onsets[indices] - events.onset_s.to_numpy()), previous, indices)
        np.testing.assert_allclose(onsets[indices], events.onset_s, atol=1e-8, rtol=0)
        events['offset_s'] = endings[indices]
        events['duration_s'] = events.offset_s - events.onset_s
        covered = np.zeros(len(events), bool)
        for lower, upper in bounds:
            covered |= ((events.onset_s + min(start, -gap) >= lower)
                        & (events.onset_s + stop <= upper) & (events.offset_s + gap <= upper))
        excluded = events.loc[~covered].copy()
        events = events.loc[covered].reset_index(drop=True)
        audited, _ = audit_trials(recording)
        for event in events.itertuples():
            trial = audited.loc[event.trial_index]
            condition = f'{"left" if trial.animal_response == 0 else "right"}_{"reward" if trial.rewarded else "omission"}'
            assert trial.usable and event.condition == condition
        trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'),
                                                  condition=('condition', 'first'), bouts=('onset_s', 'size'))
        trials = trials.reset_index().sort_values('onset_s').reset_index(drop=True)
        trials['condition_trial'] = trials.groupby('condition').cumcount() + 1
        event_trials = pd.Series(trials.index, index=trials.trial_index).loc[events.trial_index].to_numpy()
        bouts_per_trial = trials.bouts.to_numpy()
        sample_times = events.onset_s.to_numpy()[:, None] + offsets[response]
        templates = np.stack([event_signals(sample_times, onsets, event_sigma),
                              event_signals(sample_times, endings, event_sigma)], axis=-1)
        template_mean = average_bouts(templates.mean(axis=1), event_trials, bouts_per_trial)
        template_second = average_bouts((templates ** 2).mean(axis=1), event_trials, bouts_per_trial)
        template_cross = average_bouts((templates[..., 0] * templates[..., 1]).mean(axis=1),
                                      event_trials, bouts_per_trial)
        shape = (len(trials), len(units))
        rate_mean, rate_second = np.zeros(shape), np.zeros(shape)
        cross_mean = np.zeros(shape + (2,))
        spike_counts = np.zeros(shape)
        np.testing.assert_array_equal(recording.units.iloc[units.source_unit_row].id, units.id)
        event_edges = events.onset_s.to_numpy()[:, None] + edges
        print(f'{len(units)} units; {len(trials)} trials; {len(events)} bouts; {len(excluded)} excluded bouts', flush=True)
        for unit_index, row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(row)) - origin
            if np.any(np.diff(spikes) < 0):
                raise ValueError('Spike times must be sorted')
            counts = np.diff(np.searchsorted(spikes, event_edges, side='left'), axis=1)
            rates = gaussian_filter1d(counts / dt, sigma / dt, axis=1, mode='constant', truncate=4)[:, response]
            rate_mean[:, unit_index] = average_bouts(rates.mean(axis=1), event_trials, bouts_per_trial)
            rate_second[:, unit_index] = average_bouts((rates ** 2).mean(axis=1), event_trials, bouts_per_trial)
            cross_mean[:, unit_index] = average_bouts((rates[..., None] * templates).mean(axis=1), event_trials, bouts_per_trial)
            spike_counts[:, unit_index] = average_bouts(counts[:, response].sum(axis=1), event_trials, bouts_per_trial)
            if (unit_index + 1) % 80 == 0 or unit_index + 1 == len(units):
                print(f'Processed {unit_index + 1}/{len(units)} units', flush=True)
    trial_counts = np.array([trials.condition.eq(c).sum() for c in CONDITIONS])
    correlations = np.full((4, len(units), trial_counts.max(), 2), np.nan)
    windows = []
    for condition_index, condition in enumerate(CONDITIONS):
        selected = np.flatnonzero(trials.condition.eq(condition))
        values, window_bounds = rolling_correlations(rate_mean[selected], rate_second[selected],
            cross_mean[selected], template_mean[selected], template_second[selected],
            int(cfg.rolling_trials), int(cfg.minimum_trials))
        correlations[condition_index, :, :len(selected)] = values
        for rank, (lower, upper) in enumerate(window_bounds):
            positions = selected[lower:upper]
            xmean = template_mean[positions].mean(axis=0)
            xvar = template_second[positions].mean(axis=0) - xmean ** 2
            confound_r = (template_cross[positions].mean() - xmean.prod()) / np.sqrt(xvar.prod())
            windows.append(dict(condition=condition, condition_trial=rank + 1, trials=upper - lower,
                first_trial_rank=lower + 1, last_trial_rank=upper,
                first_min=trials.onset_s.iloc[positions[0]] / 60,
                last_min=trials.onset_s.iloc[positions[-1]] / 60,
                onset_offset_signal_correlation=confound_r))
    valid = correlations[np.isfinite(correlations)]
    if not len(valid):
        raise ValueError('No defined correlations')
    color_limit = min(1., max(.1, np.ceil(abs(valid).max() * 10) / 10))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(output / 'cache/correlations.npz', correlations=correlations,
        conditions=np.array(CONDITIONS), event_types=np.array(['onset', 'offset']), unit_ids=units.id.to_numpy(),
        row_order=order, trial_counts=trial_counts, rate_mean=rate_mean, rate_second=rate_second,
        cross_mean=cross_mean, template_mean=template_mean, template_second=template_second,
        mean_bout_spike_counts=spike_counts, color_limit=color_limit)
    trials.to_csv(output / 'trials.csv', index=False)
    events.to_csv(output / 'included_bouts.csv', index=False)
    excluded.to_csv(output / 'excluded_bouts.csv', index=False)
    previous_order.to_csv(output / 'row_order.csv', index=False)
    pd.DataFrame(windows).to_csv(output / 'window_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    summaries = []
    for c, condition in enumerate(CONDITIONS):
        for u, unit in units.iterrows():
            for e, event in enumerate(['onset', 'offset']):
                scores = correlations[c, u, :trial_counts[c], e]
                finite = scores[np.isfinite(scores)]
                summaries.append(dict(unit_id=unit.id, region=unit.ccf_acronym, label=unit.label,
                    condition=condition, event=event, defined_windows=len(finite),
                    median_r=np.median(finite) if len(finite) else np.nan))
    pd.DataFrame(summaries).to_csv(output / 'unit_correlation_summary.csv', index=False)
    (output / 'methods.txt').write_text(
        'December 10 population onset/offset association\n\n'
        'The cohort and neuron order match the prior pooled population figure (first-five-minute response timing).\n'
        'Each data window contains 20 consecutive trials of one condition, advanced one trial at a time: '
        '10 preceding trials, the central trial, and 9 following trials. Edge windows truncate (minimum 10).\n'
        'Use raw 100 ms spike-count bins over -0.5 to +3 s around each retained bout onset; '
        'Gaussian smooth firing rates with sigma=100 ms using 400 ms of observed padding. '
        'No per-trial z-score or baseline subtraction.\n'
        'Detect bouts globally from both spouts using gaps >0.5 s. End = final contact in each bout. '
        'Event signals sum Gaussian bumps (sigma=100 ms, support +/-400 ms) at all actual bout onsets or ends '
        'within each sampled snippet, including neighboring bouts. Scores are zero-lag Pearson r; no lag maximization.\n'
        'Correlate paired neural/event time-bin samples, NOT the averaged response curve. '
        'Average sufficient moments within bouts, then within trials, then across trials, giving every trial equal weight. '
        'Multiple bouts and overlapping snippets can reuse time samples; these are descriptive associations, not independent observations.\n'
        'Positive r indicates greater firing near the event signal; negative r indicates reduced firing. '
        'Constant neural activity gives NaN (gray). Retain sparse units without a significance filter.\n'
        'Both figures use identical neuron order and one linear symmetric color range covering all finite scores. '
        'Onset and offset signals may be correlated; window_support.csv reports that correlation. '
        'No p-values, causal interpretation, or independent onset/offset attribution is implied.\n')
    for e in range(2):
        print(plot(cfg, units, order, correlations, trial_counts, color_limit, e), flush=True)
    print(f'Correlation range {valid.min():.3f} to {valid.max():.3f}; shared color limits ±{color_limit:g}', flush=True)
