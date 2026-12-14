"""Condition-specific peak timing occupancy and firing-rate-ordered population views."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording


def behavioral_firing_rates(recording_id, unit_ids):
    with Recording(recording_id) as recording:
        intervals = recording.intervals('behavior')
        duration = np.diff(intervals, axis=1).sum()
        if duration <= 0:
            raise ValueError('No behavioral recording duration.')
        positions = pd.Index(recording.units.id).get_indexer(unit_ids)
        if (positions < 0).any():
            raise ValueError('Analysis units must occur in the recording.')
        counts = []
        for position in positions:
            spikes = recording.spikes(int(position))
            counts.append(np.diff(np.searchsorted(spikes, intervals, side='left'), axis=1).sum())
    return pd.Series(np.array(counts) / duration, index=unit_ids, name='mean_firing_rate_hz'), float(duration)


def timing_fractions(latency, tolerance=.1):
    """Use all available trial windows as denominator, including undefined peaks."""
    finite = np.isfinite(latency)
    near = finite & (np.abs(latency) <= tolerance + 1e-9)
    before = finite & (latency < -tolerance - 1e-9)
    after = finite & (latency > tolerance + 1e-9)
    categories = np.stack([before, near, after, ~finite], axis=-1)
    assert (categories.sum(axis=-1) == 1).all()
    fractions = categories.mean(axis=1)
    np.testing.assert_allclose(fractions.sum(axis=-1), 1)
    return fractions


def run(source, minute_range=(30., 40.), tolerance=.1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from .green_peak_timing import run as plot_green

    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    output = source / 'condition_timing_distribution'
    output.mkdir(exist_ok=True)
    units = pd.read_csv(Path(cfg.source) / 'units.csv').set_index('id')
    with np.load(source / 'cache/peak_timing.npz') as cache:
        latencies = cache['latency_s']
        boundary = cache['boundary_peak']
        ids = cache['unit_ids']
        conditions = cache['conditions'].tolist()
        events = cache['event_types'].tolist()
        trial_counts = cache['trial_counts']
    assert len(ids) == len(np.unique(ids))
    units = units.loc[ids]
    rates, duration = behavioral_firing_rates(cfg.recording, ids)
    order = np.lexsort((ids, -rates.to_numpy()))
    ordered = units.iloc[order][['source_unit_row', 'ccf_acronym', 'label']].copy()
    ordered.insert(0, 'row_rank', np.arange(1, len(order) + 1))
    ordered['mean_firing_rate_hz'] = rates.reindex(ordered.index)
    ordered.to_csv(output / 'firing_rate_row_order.csv')
    plot_green(source / 'pooled_trials/by_outcome', minute_range=minute_range,
               tolerance=tolerance, firing_rates=rates)

    names = ['before', 'near', 'after', 'undefined']
    fractions = np.empty((len(events), len(ids), len(conditions), len(names)))
    records, summaries = [], []
    for event_index, event in enumerate(events):
        for condition_index, condition in enumerate(conditions):
            n = int(trial_counts[condition_index])
            values = latencies[condition_index, :, :n, event_index]
            edges = boundary[condition_index, :, :n, event_index]
            fraction = timing_fractions(values, tolerance)
            fractions[event_index, :, condition_index] = fraction
            for u, unit_id in enumerate(ids):
                row = dict(unit_id=unit_id, event=event, condition=condition,
                           trial_windows=n, mean_firing_rate_hz=rates.loc[unit_id],
                           edge_peak_fraction=float(edges[u].mean()))
                row.update({name + '_fraction': fraction[u, k] for k, name in enumerate(names)})
                records.append(row)
            defined = np.isfinite(values)
            interior = defined & ~edges
            valid_counts = interior.sum(axis=1)
            for k, name in enumerate(names):
                # Secondary descriptive check: exclude search-window boundary maxima.
                if name == 'undefined':
                    interior_mean = np.nan
                else:
                    if name == 'before':
                        mask = values < -tolerance - 1e-9
                    elif name == 'near':
                        mask = np.abs(values) <= tolerance + 1e-9
                    else:
                        mask = values > tolerance + 1e-9
                    per_unit = np.divide((mask & interior).sum(axis=1), valid_counts,
                                         out=np.full(len(ids), np.nan), where=valid_counts > 0)
                    interior_mean = np.nanmean(per_unit)
                summaries.append(dict(event=event, condition=condition, category=name,
                                      mean_neuron_fraction=fraction[:, k].mean(),
                                      mean_neuron_fraction_interior_peaks_only=interior_mean,
                                      neurons_with_interior_peaks=int((valid_counts > 0).sum()),
                                      trial_windows_per_neuron=n,
                                      boundary_fraction_of_defined=edges.sum()/defined.sum()))
    pd.DataFrame(records).to_csv(output / 'per_neuron_timing_fractions.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'population_timing_fractions.csv', index=False)
    condition_order = [conditions.index(name) for name in
                       ['left_reward', 'right_reward', 'left_omission', 'right_omission']]
    labels = ['Left\nreward', 'Right\nreward', 'Left\nomission', 'Right\nomission']
    colors = ['#2874ac', '#36bd27', '#d7524d', '#bdbdbd']
    category_labels = ['Before (< −100 ms)', 'Near (±100 ms)', 'After (> +100 ms)', 'Undefined peak']
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for e, ax in enumerate(axes):
        means = fractions[e].mean(axis=0)[condition_order] * 100
        bottom = np.zeros(len(conditions))
        for k, color in enumerate(colors):
            ax.bar(np.arange(4), means[:, k], bottom=bottom, color=color, width=.65)
            for x, value in enumerate(means[:, k]):
                if value >= 4:
                    ax.text(x, bottom[x]+value/2, f'{value:.1f}%', ha='center', va='center', fontsize=11)
            bottom += means[:, k]
        ax.set(xticks=np.arange(4), xticklabels=[f'{label}\n{trial_counts[c]} windows' for label, c in zip(labels, condition_order)],
               ylim=(0, 100), title=f'Bout {events[e]}')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean percentage of trial windows per neuron')
    fig.suptitle('December 10 · Peak timing by choice and outcome', fontsize=20, y=.98)
    fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(colors, category_labels)],
               loc='upper center', bbox_to_anchor=(.5, .915), ncol=4, frameon=False)
    fig.text(.5, .018, f'Whole recording · {len(ids)} neurons weighted equally · Rolling 5-trial averages within each condition · Search window: −0.5 to +0.5 s',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.07, right=.985, top=.80, bottom=.19, wspace=.1)
    fig.savefig(output / 'population_peak_timing_by_condition.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(17, 15), sharex=True, sharey=True)
    metadata_colors = {'CP': '#c99419', 'ACB': '#334b62', 'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'}
    for e in range(len(events)):
        for k, cmap in enumerate(['Blues', 'Greens', 'Reds', 'Greys']):
            ax = axes[e, k]
            image = ax.imshow(fractions[e, order][:, condition_order, k] * 100,
                              cmap=cmap, vmin=0, vmax=100, aspect='auto', interpolation='nearest',
                              extent=[-.5, 3.5, len(ids)+.5, .5])
            ax.set_xticks(range(4), labels, fontsize=10)
            ax.tick_params(axis='x', labelbottom=True)
            ax.set_title(f'Bout {events[e]} · {category_labels[k]}', fontsize=12, pad=10)
            ax.set_yticks([1, 100, 200, 318])
            if k == 0:
                ax.set_ylabel('Neuron rank · highest → lowest mean firing rate', labelpad=25)
                for x, field in [(-.09, 'ccf_acronym'), (-.055, 'label')]:
                    strip = ax.inset_axes([x, 0, .025, 1])
                    rgb = np.array([to_rgb(metadata_colors[value]) for value in ordered[field]])[:, None, :]
                    strip.imshow(rgb, aspect='auto', interpolation='nearest', origin='upper')
                    strip.set_axis_off()
                ax.tick_params(axis='y', pad=25, length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
        
    for k in range(4):
        bar = fig.colorbar(axes[0, k].images[0], ax=list(axes[:, k]), location='bottom',
                           fraction=.025, pad=.055, ticks=[0, 50, 100])
        bar.set_label('Trial windows (%)', fontsize=10)
    fig.suptitle('December 10 · Timing distributions for each neuron', fontsize=21, y=.98)
    fig.legend(handles=[Patch(color=color, label=name) for name, color in metadata_colors.items()],
               loc='upper center', bbox_to_anchor=(.5, .955), ncol=5, frameon=False)
    fig.text(.5, .015, 'Whole recording · Same neuron order as the green-band figures · Four categories sum to 100% for each neuron and condition',
             ha='center', fontsize=11)
    fig.savefig(output / 'per_neuron_peak_timing_by_condition.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(summary.pivot(index=['event', 'condition'], columns='category', values='mean_neuron_fraction').round(3).to_string())
    print(f'Behavior duration: {duration:.3f} s; mean firing rates: {rates.min():.4f}–{rates.max():.4f} Hz.')
    print(output)
    (output / 'methods.txt').write_text(
        f'Source: {source}. All recording conditions; {len(ids)} neurons. Mean firing rate is raw '
        f'spike count in behavior intervals divided by {duration:.6f} s. Descending shared neuron order. '
        'Green-band plots retain original five-trial WITHIN-OUTCOME averages and minutes 30–40. '
        'Condition distributions use existing five-trial WITHIN-CHOICE/OUTCOME averages to avoid mixing '
        'left and right choices. Multiple bouts are averaged within trial before trial-window averaging. '
        'Peak search: -0.5 to +0.5 s, 100 ms bins, 100 ms Gaussian time smoothing. '
        f'Before < -{tolerance:g} s, near absolute latency <= {tolerance:g} s, after > {tolerance:g} s; '
        'finite plateau midpoints retained, flat or separately tied peaks undefined. '
        'Denominator is all available condition windows for each neuron, including undefined peaks; '
        'population bars are equal-neuron averages. Windows overlap and are not independent samples. '
        'Boundary maxima retained in plots; table also reports an interior-peaks-only sensitivity summary '
        'using per-neuron defined interior peaks as denominator. Descriptive timing occupancy, not '
        'significant activation, inhibition, selectivity, or causal encoding.\n')
