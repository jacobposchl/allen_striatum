"""Display temporally softened near-offset peak bands without mixing neuron rows."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def run_average_comparison(source, windows, minute_range=(30., 40.), tolerance=.1, sigma=1., pool_outcomes=False, event='offset'):
    """Recompute peaks from trial responses, keeping display softening fixed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from omegaconf import OmegaConf
    from .pooled_bout_peak_timing import pool_peak_times
    from .bout_event_peak_timing import peak_timing

    if not windows or any(window < 1 for window in windows):
        raise ValueError('Averaging windows must be positive integers.')
    source = Path(source)
    settings = OmegaConf.load(source / 'config.yaml')
    prepared = bool(settings.get('prepared_population', False))
    session_title = settings.get('session_title', 'December 10')
    raw_source = source if prepared else Path(settings.source)
    raw_trials = pd.read_csv(raw_source / 'trials.csv')
    with np.load(raw_source / 'cache/peak_timing.npz') as cache:
        rates, offsets = cache['trial_rate_hz'], cache['offsets_s']
        unit_ids, event_types = cache['unit_ids'], cache['event_types']
    if event not in event_types:
        raise ValueError(f'Unknown bout event: {event}')
    event_index = int(np.flatnonzero(event_types == event)[0])
    output = source / 'zoom/averaging_comparison'
    output.mkdir(parents=True, exist_ok=True)
    start, stop = minute_range
    edges = np.linspace(start, stop, 2001)
    grid = (edges[:-1] + edges[1:]) / 2
    cmap = LinearSegmentedColormap.from_list('white_green', ['white', '#20b020'])
    for outcome in (['pooled'] if pool_outcomes else ['rewarded', 'omission']):
        if prepared:
            if not pool_outcomes:
                raise ValueError('Prepared population comparisons require pooled outcomes')
            trials = raw_trials
            cache_path = source / 'cache/peak_timing.npz'
        elif pool_outcomes:
            trials = pd.concat([pd.read_csv(source / f'{name}_trials.csv')
                                for name in ['rewarded', 'omission']], ignore_index=True)
            trials = trials.sort_values('onset_s').reset_index(drop=True)
            cache_path = source.parent / 'cache/peak_timing.npz'
        else:
            trials = pd.read_csv(source / f'{outcome}_trials.csv')
            cache_path = source / 'cache' / f'{outcome}_peak_timing.npz'
        indices = pd.Index(raw_trials.trial_index).get_indexer(trials.trial_index)
        assert (indices >= 0).all() and len(np.unique(indices)) == len(indices)
        with np.load(cache_path) as cache:
            np.testing.assert_array_equal(unit_ids, cache['unit_ids'])
            np.testing.assert_array_equal(trials.trial_index, cache['trial_index'])
            order = cache['row_order']
        selected_rates = rates[indices]
        minutes = trials.onset_s.to_numpy() / 60
        rows = (len(windows) + 1) // 2
        fig, axes = plt.subplots(rows, 2, figsize=(24, 9 * rows), squeeze=False,
                                 sharex=True, sharey=True)
        fig.subplots_adjust(left=.055, right=.985, bottom=.075, top=.91,
                            hspace=.13, wspace=.055)
        for ax, window in zip(axes.flat, windows):
            latency, _, support = pool_peak_times(selected_rates, offsets, window, (window + 1) // 2)
            if window == 1:
                expected, _ = peak_timing(selected_rates, offsets)
                np.testing.assert_allclose(latency, expected.transpose(1, 0, 2), equal_nan=True)
            middle = len(trials) // 2
            lower, upper = support[middle]
            expected, _ = peak_timing(selected_rates[lower:upper].mean(axis=0, dtype=np.float64), offsets)
            np.testing.assert_allclose(latency[:, middle], expected, equal_nan=True)
            values = latency[order, :, event_index]
            strength = green_band_image(values, minutes, grid, tolerance, sigma)
            strength[strength < .05] = 0
            ax.imshow(strength, origin='upper', aspect='auto', interpolation='nearest',
                      extent=[start, stop, len(order)+.5, .5], cmap=cmap,
                      norm=PowerNorm(.5, vmin=0, vmax=1))
            ax.set_title(f'{window}-trial average', fontsize=19, pad=12)
            ax.set(xticks=np.arange(start, stop+1), yticks=np.unique(np.r_[1, np.arange(50, len(order), 50), len(order)]))
            ax.spines[['top', 'right']].set_visible(False)
        for ax in list(axes.flat)[len(windows):]:
            ax.set_visible(False)
        outcome_title = 'Reward + omission pooled' if pool_outcomes else outcome.title()
        fig.suptitle(f'{session_title} · {outcome_title} · Peaks near lick-bout {event}', fontsize=26, y=.978)
        population = settings.get('population_label', 'neurons')
        fig.text(.52, .945, f'All {len(order)} {population} · Same row order · Green: peak within ±{tolerance*1000:g} ms of {event}',
                 ha='center', fontsize=16)
        fig.supxlabel('Recording time (min)', y=.042, fontsize=17)
        fig.supylabel('Neuron rank · original shared order', x=.012, fontsize=17)
        fig.text(.055, .016, f'Identical display softening in every panel: σ = {sigma:g} trial. White: other peak times or undefined peaks.', fontsize=13)
        path = output / f'bout_{event}_green_{outcome}_{"-".join(map(str, windows))}trial_averages_{start:g}-{stop:g}min.png'
        fig.savefig(path, dpi=200, facecolor='white')
        plt.close(fig)
        print(path)
    grouping = 'across rewarded and omission trials in chronological order' if pool_outcomes else 'within outcome'
    prefix = 'pooled_' if pool_outcomes else ''
    (output / f'methods_{event}_{prefix}{start:g}-{stop:g}min.txt').write_text(
        f'Event: {event}. Green color: #20b020. Raw response source: {raw_source}. Windows: {windows}. Average firing curves {grouping}, '
        'pooling choices, before finding peak latency; do not average latencies. '
        'Underlying responses retain 100 ms bins and 100 ms Gaussian temporal smoothing. '
        'One-trial averaging therefore removes across-trial averaging only. '
        'Windows include floor(N/2) preceding trials and N-floor(N/2)-1 following trials; '
        'require ceil(N/2) trials at recording boundaries. Compute before cropping to minutes '
        f'{start:g}–{stop:g}. Preserve original shared neuron order. '
        f'Green means finite peak within ±{tolerance:g} s. Gaussian display softening σ={sigma:g} trial '
        'within finite runs, no row blending or bridging missing runs. Interpolate display strength '
        'onto recording time; hide strength <0.05 and use square-root intensity normalization. '
        'White includes both non-green timings and undefined peaks. Original five-trial outputs preserved.\n')


def green_band_image(latency, minutes, grid, tolerance=.1, sigma=1., return_validity=False):
    """Smooth a near-zero indicator inside finite runs; leave missing cells blank."""
    edges = np.r_[minutes[0]-(minutes[1]-minutes[0])/2,
                  (minutes[:-1]+minutes[1:])/2,
                  minutes[-1]+(minutes[-1]-minutes[-2])/2]
    result = np.zeros((len(latency), len(grid)))
    observed = np.zeros_like(result, dtype=bool)
    for row, values in enumerate(latency):
        finite = np.isfinite(values)
        changes = np.diff(np.r_[False, finite, False].astype(int))
        for first, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            mask = (np.abs(values[first:stop]) <= tolerance + 1e-9).astype(float)
            soft = gaussian_filter1d(mask, sigma=sigma, mode='nearest', truncate=3)
            selected = (grid >= edges[first]) & (grid < edges[stop])
            result[row, selected] = np.interp(grid[selected], minutes[first:stop], soft)
            observed[row, selected] = True
    return (result, observed) if return_validity else result



def green_pattern_order(strengths, observed):
    """Arrange similar temporal patterns together using only jointly observed times."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    patterns = np.concatenate(strengths, axis=1)
    valid = np.concatenate(observed, axis=1)
    # Rows without visible green carry no green-pattern ordering information.
    active = np.flatnonzero(np.any(patterns >= .05, axis=1))
    inactive = np.flatnonzero(~np.any(patterns >= .05, axis=1))
    distances = np.zeros((len(active), len(active)))
    for i, first in enumerate(active):
        for j in range(i + 1, len(active)):
            second = active[j]
            outcome_distances = []
            for values, coverage in zip(strengths, observed):
                overlap = coverage[first] & coverage[second]
                if overlap.any():
                    outcome_distances.append(np.mean((values[first, overlap] - values[second, overlap]) ** 2))
            distance = np.sqrt(np.mean(outcome_distances)) if outcome_distances else 1.
            distances[i, j] = distances[j, i] = distance
    if len(active) > 1:
        tree = linkage(squareform(distances), method='average', optimal_ordering=True)
        active = active[leaves_list(tree)]
    order = np.r_[active, inactive]
    np.testing.assert_array_equal(np.sort(order), np.arange(len(patterns)))
    return order, valid.mean(axis=1)


def run(source, minute_range=(30., 40.), tolerance=.1, sigma=1., firing_rates=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
    from matplotlib.patches import Patch

    source = Path(source)
    output = source / 'zoom'
    output.mkdir(exist_ok=True)
    start, stop = minute_range
    edges = np.linspace(start, stop, 2001)
    grid = (edges[:-1] + edges[1:]) / 2
    metadata = pd.read_csv(source / 'row_order.csv').sort_values('row_rank')
    outcomes = ['rewarded', 'omission']
    strengths, observed = [], []
    for outcome in outcomes:
        trials = pd.read_csv(source / f'{outcome}_trials.csv')
        minutes = trials.onset_s.to_numpy() / 60
        with np.load(source / 'cache' / f'{outcome}_peak_timing.npz') as cache:
            np.testing.assert_array_equal(cache['trial_index'], trials.trial_index)
            np.testing.assert_array_equal(cache['unit_ids'][cache['row_order']], metadata.id)
            index = int(np.flatnonzero(cache['event_types'] == 'offset')[0])
            values = cache['latency_s'][cache['row_order'], :, index]
        strength, coverage = green_band_image(values, minutes, grid, tolerance, sigma, return_validity=True)
        strengths.append(strength)
        observed.append(coverage)
    if firing_rates is None:
        order, coverage = green_pattern_order(strengths, observed)
        order_name = 'similarity'
        order_label = 'shared green-pattern order'
        order_description = f'green/gap patterns during minutes {start:g}–{stop:g}'
    else:
        rates = firing_rates.reindex(metadata.id).to_numpy()
        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError('Every displayed neuron needs a finite, nonnegative mean firing rate.')
        order = np.lexsort((metadata.id.to_numpy(), -rates))
        coverage = np.concatenate(observed, axis=1).mean(axis=1)
        order_name = 'firing_rate'
        order_label = 'mean firing rate · highest → lowest'
        order_description = 'mean firing rate across the behavioral recording (highest first)'
    ordered_metadata = metadata.iloc[order][['row_rank', 'id', 'ccf_acronym', 'label']].copy()
    ordered_metadata = ordered_metadata.rename(columns={'row_rank': 'original_row_rank'})
    ordered_metadata.insert(0, 'row_rank', np.arange(1, len(order) + 1))
    ordered_metadata['observed_time_fraction'] = coverage[order]
    if firing_rates is not None:
        ordered_metadata['mean_firing_rate_hz'] = rates[order]
    ordered_metadata.to_csv(output / f'green_{order_name}_row_order_{start:g}-{stop:g}min.csv', index=False)
    colors = {'CP': '#c99419', 'ACB': '#334b62', 'D1': '#7b3294',
              'D2': '#008837', 'Unlabeled': '#bdbdbd'}
    cmap = LinearSegmentedColormap.from_list('white_bright_green', ['white', '#39ff14'])
    for outcome, strength in zip(outcomes, strengths):
        strength = strength[order].copy()
        strength[strength < .05] = 0
        assert np.isfinite(strength).all() and strength.min() >= 0 and strength.max() <= 1 + 1e-12
        fig = plt.figure(figsize=(20, 11))
        layout = fig.add_gridspec(1, 3, width_ratios=[.012, .012, 1],
                                 left=.085, right=.975, bottom=.105, top=.81, wspace=.009)
        region_ax = fig.add_subplot(layout[0, 0])
        cell_ax = fig.add_subplot(layout[0, 1])
        ax = fig.add_subplot(layout[0, 2])
        for strip, field, title in [(region_ax, 'ccf_acronym', 'Region'), (cell_ax, 'label', 'Type')]:
            rgb = np.array([to_rgb(colors[value]) for value in ordered_metadata[field]])[:, None, :]
            strip.imshow(rgb, aspect='auto', interpolation='nearest', origin='upper',
                         extent=[0, 1, len(order) + .5, .5])
            strip.set_xticks([])
            strip.set_yticks([])
            strip.set_title(title, fontsize=9, rotation=90, pad=8)
            for spine in strip.spines.values():
                spine.set_visible(False)
        ticks = [1, 50, 100, 150, 200, 250, 300, len(order)]
        region_ax.set_yticks(ticks)
        region_ax.tick_params(axis='y', length=0, pad=10)
        region_ax.set_ylabel(f'Neuron rank · {order_label}', fontsize=14, labelpad=14)
        ax.imshow(strength, origin='upper', aspect='auto', interpolation='nearest',
                  extent=[start, stop, len(order) + .5, .5], cmap=cmap,
                  norm=PowerNorm(.5, vmin=0, vmax=1))
        ax.set(xlabel='Recording time (min)', xticks=np.arange(start, stop + 1), yticks=[])
        ax.xaxis.label.set_size(14)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        fig.suptitle(f'December 10 · {outcome.title()} · Peaks near lick-bout offset', fontsize=23, y=.965)
        fig.text(.53, .915, f'All {len(order)} neurons · {"Shared similarity order" if firing_rates is None else "Highest → lowest mean firing rate"} · Green: peak within ±{tolerance*1000:g} ms of offset',
                 ha='center', fontsize=14)
        fig.legend(handles=[Patch(color=color, label=name) for name, color in colors.items()],
                   loc='upper center', bbox_to_anchor=(.53, .89), ncol=5, frameon=False, fontsize=13)
        fig.text(.085, .035, f'Same neuron order in both figures, based on {order_description}. '
                 f'Time softening: σ = {sigma:g} trial. White: other timings or undefined peaks.', fontsize=11)
        path = output / f'bout_offset_green_{order_name}_{outcome}_rows1-{len(order)}_{start:g}-{stop:g}min.png'
        fig.savefig(path, dpi=200, facecolor='white')
        plt.close(fig)
        print(path)
    if firing_rates is not None:
        (output / f'green_firing_rate_methods_{start:g}-{stop:g}min.txt').write_text(
            'Original five-trial within-outcome peak timing estimates and green-band display preserved. '
            'Rows sorted by descending mean firing rate over the complete behavioral recording, '
            'calculated as spike count in behavior intervals divided by their summed duration. '
            f'Green: finite peak within ±{tolerance:g} s of offset; display softening sigma={sigma:g} trial. '
            'No smoothing across neurons or missing runs. White: other peak timings or undefined peaks.\n')
        return
    (output / f'green_similarity_methods_{start:g}-{stop:g}min.txt').write_text(
        f'Source: {source}/cache. Original five-trial within-outcome offset peak estimates; all neurons. '
        f'Green: absolute finite latency <= {tolerance:g} s. Gaussian soften binary indicator within '
        f'finite runs, sigma {sigma:g} outcome trial; no mixing neurons or bridging missing runs. '
        'Interpolate to 2000 equal recording-time samples, using full trial sequences before cropping. '
        'Ordering uses the unthresholded softened indicators in the displayed time range. For each '
        'pair, compute squared differences over jointly observed times separately within each outcome, '
        'average the available outcome means equally, and take the square root. Pairs with no jointly '
        'observed time receive maximum distance 1. Average-linkage hierarchical ordering with optimal '
        'leaf ordering gives a shared permutation, without assigning discrete clusters. Rows with no '
        'strength >=0.05 in either outcome are appended in original order. Missing estimates are '
        'excluded from distance calculations, never imputed as observed non-green values. Ordering '
        'is descriptive; small overlaps can make sparse-row placement uncertain. Display hides '
        'strength <0.05 and uses square-root intensity normalization. Original figures preserved.\n')
