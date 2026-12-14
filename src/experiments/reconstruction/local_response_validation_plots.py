"""Local response prevalence, split-half reliability, and held-out temporal changes."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba, ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from src.experiments.reconstruction.pooled_data import CONDITIONS
from src.experiments.reconstruction.conditional_group_plots import GROUP_COLORS, REGION_COLORS, CELL_COLORS, save


def plot_single_trial_firing_change(cfg, output, trial_number, spike_counts, changes):
    """Most active half of units, ordered by standardized response-shape similarity."""
    centered = changes - changes.mean(axis=1, keepdims=True)
    deviation = changes.std(axis=1, keepdims=True)
    varying = np.ptp(changes, axis=1, keepdims=True) > 0
    standardized = np.divide(centered, deviation, out=np.zeros_like(centered), where=varying)
    selected = np.argsort(-spike_counts, kind='stable')[:len(changes) // 2]
    distances = pdist(standardized[selected], metric='euclidean')
    order = selected[leaves_list(linkage(distances, method='average', optimal_ordering=True))]
    with plt.rc_context({'font.size': 20}):
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(standardized[order], aspect='auto', interpolation='nearest', cmap='RdBu_r',
                  vmin=-3, vmax=3, extent=[-.5, 3, len(order) + .5, .5])
        ax.axvline(0, color='black', lw=1.4, ls='--')
        ax.set(yticks=[], xticks=[-.5, 0, 3], xticklabels=['−0.5', '0', '+3'])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
        ax.tick_params(axis='x', labelsize=20, width=1.2, length=5)
        name = f'single_trial_{trial_number:03d}_active_half_row_zscore'
        save(fig, output, name, cfg)
    return output / f'{name}.png', order


def plot_pooled_prevalence(cfg, output, trials, labels, family_count):
    """Pool all neuron–trial assignments within the original recording segments."""
    if labels.shape[0] != len(trials) or not np.isin(labels, np.arange(family_count)).all():
        raise ValueError('Expected a valid response-family assignment for every trial and neuron.')
    segments = np.sort(trials.time_segment.unique())
    edges = np.linspace(trials.onset_s.min() / 60, trials.onset_s.max() / 60, len(segments) + 1)
    rows = []
    for i, segment in enumerate(segments):
        selected = trials.time_segment.eq(segment).to_numpy()
        fractions = np.bincount(labels[selected].ravel(), minlength=family_count) / labels[selected].size
        rows.append(dict(time_segment=segment, start_min=edges[i], end_min=edges[i + 1],
                         trials=int(selected.sum()),
                         **{f'fraction_R{k + 1}': value for k, value in enumerate(fractions)}))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'pooled_response_prevalence.csv', index=False)
    with plt.rc_context({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, ax = plt.subplots(figsize=(13, 5.5))
        fig.subplots_adjust(left=.09, right=.99, bottom=.15, top=.73)
        bottom = np.zeros(len(segments))
        for k in range(family_count):
            values = table[f'fraction_R{k + 1}'].to_numpy()
            ax.bar((edges[:-1] + edges[1:]) / 2, values, bottom=bottom,
                   width=np.diff(edges) * .96, color=GROUP_COLORS[k], label=f'R{k + 1}')
            bottom += values
        ax.set(xlim=(0, edges[-1]), ylim=(0, 1), yticks=[0, .25, .5, .75, 1],
               xlabel='Recording time (min)', ylabel='Response-family prevalence')
        fig.suptitle('December 10 · When each response family occurs', fontsize=18, y=.98)
        fig.text(.5, .90, f'All {len(trials)} trials · {labels.shape[1]} neurons · All choices and outcomes pooled', ha='center')
        fig.legend(loc='upper center', bbox_to_anchor=(.5, .865), ncol=family_count, frameon=False)
        save(fig, output, 'temporal_prevalence_pooled', cfg)
    return table


def plot_response_sequences(cfg, output, trials, units, labels, family_count):
    """Order categorical sequences by same-trial agreement across the session."""
    if labels.shape != (len(trials), len(units)) or not np.isin(labels, np.arange(family_count)).all():
        raise ValueError('Expected one valid response-family label per neuron and trial.')
    chronological = np.argsort(trials.onset_s.to_numpy(), kind='stable')
    sequences = labels[chronological].T
    # Hamming treats family IDs as categories, not numeric response magnitudes.
    distances = pdist(sequences, metric='hamming')
    order = leaves_list(linkage(distances, method='average', optimal_ordering=True))
    cell_ranks = units.iloc[order].label.map({'D1': 0, 'D2': 1, 'Unlabeled': 2})
    if cell_ranks.isna().any():
        raise ValueError('Unexpected cell label in response sequence ordering.')
    order = order[np.argsort(cell_ranks.to_numpy(), kind='stable')]
    ordered_units = units.iloc[order][['id', 'ccf_acronym', 'label']].reset_index(drop=True)
    ordered_units.insert(0, 'neuron_rank', np.arange(1, len(units) + 1))
    sequence_table = pd.DataFrame(sequences[order] + 1,
                                  columns=[f'trial_{i + 1}' for i in range(len(trials))])
    pd.concat([ordered_units, sequence_table], axis=1).to_csv(output / 'response_family_sequences.csv', index=False)
    trial_table = trials.iloc[chronological][['stored_trial_index', 'onset_s', 'condition', 'split']].copy()
    trial_table.insert(0, 'plotted_trial', np.arange(1, len(trials) + 1))
    trial_table.to_csv(output / 'response_family_sequence_trials.csv', index=False)
    with plt.rc_context({'font.size': 12}):
        fig = plt.figure(figsize=(17, 11))
        ax = fig.add_axes([.115, .11, .87, .70])
        ax.imshow(sequences[order], cmap=ListedColormap(GROUP_COLORS[:family_count]),
                  vmin=-.5, vmax=family_count - .5, interpolation='nearest', aspect='auto',
                  extent=[.5, len(trials) + .5, len(units) + .5, .5])
        ax.set(xlabel='Trial (all choices and outcomes · first → last)', yticks=[],
               xticks=[1, 100, 200, 300, 400, 500, len(trials)])
        for boundary in np.flatnonzero(ordered_units.label.to_numpy()[1:] != ordered_units.label.to_numpy()[:-1]) + 1:
            ax.axhline(boundary + .5, color='white', linewidth=1.3)
        for col, field, palette, title in [(0, 'ccf_acronym', REGION_COLORS, 'Region'),
                                           (1, 'label', CELL_COLORS, 'Type')]:
            strip = fig.add_axes([.080 + .015 * col, .11, .009, .70])
            rgba = np.array([to_rgba(palette.get(value, '#bdbdbd')) for value in units.iloc[order][field]])[:, None]
            strip.imshow(rgba, aspect='auto', interpolation='nearest',
                         extent=[0, 1, len(units) + .5, .5])
            strip.set(xticks=[], yticks=[])
            strip.set_title(title, fontsize=9, rotation=90, pad=8)
            if col == 0:
                strip.set(yticks=[1, 50, 100, 150, 200, 250, 300, len(units)],
                          ylabel='Neuron rank · D1, D2, unlabeled · sequence similarity within groups')
            for spine in strip.spines.values():
                spine.set_visible(False)
        fig.suptitle('December 10 · Response-family sequences across trials', fontsize=21, y=.97)
        fig.text(.53, .925, f'{len(units)} neurons · {len(trials)} trials · One assignment per neuron per trial · No temporal smoothing', ha='center')
        response_handles = [Patch(color=GROUP_COLORS[k], label=f'R{k + 1}') for k in range(family_count)]
        fig.legend(handles=response_handles, loc='upper center', bbox_to_anchor=(.53, .91), ncol=family_count, frameon=False)
        metadata = {**REGION_COLORS, **CELL_COLORS}
        fig.legend(handles=[Patch(color=color, label=name) for name, color in metadata.items()],
                   loc='lower center', bbox_to_anchor=(.53, .015), ncol=5, frameon=False)
        save(fig, output, 'response_family_sequences', cfg)
    return order


def plot_results(cfg, output, reference, trials, units, cells, frequencies, reliability, split_prevalence,
                 templates, times, validation_curves, comparisons, examples, local_pred, local_held):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = GROUP_COLORS[:len(templates)]
    held_count = int(cells.loc[cells.eligible, 'heldout_trials'].sum())
    names = ['Left · Reward', 'Right · Reward', 'Left · Omission', 'Right · Omission']
    start, stop = trials.onset_s.min() / 60, trials.onset_s.max() / 60
    width = (stop - start) / 10
    centers = start + (np.arange(10) + .5) * width
    order_frame = pd.read_csv(reference / 'neuron_memberships.csv').set_index('unit_id').loc[units.id]
    order = np.argsort(order_frame.display_rank.to_numpy())

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.99, top=.85, bottom=.16, hspace=.22, wspace=.08)
    for c, ax in enumerate(axes.flat):
        for segment in range(10):
            cell = segment * 4 + c
            row = cells.iloc[cell]
            if not row.eligible:
                ax.bar(centers[segment], 1, width=width * .94, color='#eeeeee', hatch='///', edgecolor='#bbbbbb', linewidth=.3)
            else:
                values = frequencies[cell].mean(0)
                bottom = 0
                for k, value in enumerate(values):
                    ax.bar(centers[segment], value, bottom=bottom, width=width * .94, color=colors[k])
                    bottom += value
            ax.text(centers[segment], 1.025, str(row.training_trials), ha='center', fontsize=9)
        ax.set(title=names[c], xlim=(start, stop), ylim=(0, 1.08), yticks=[0, .25, .5, .75, 1])
    fig.suptitle('December 10 · When each response family occurs\nFraction of neuron × trial predictions; numbers above bars are training trials', fontsize=17)
    fig.supxlabel('Recording time (min)', y=.09)
    fig.supylabel('Response-family prevalence')
    handles = [Patch(color=color, label=f'R{k + 1}') for k, color in enumerate(colors)]
    handles.append(Patch(facecolor='#eeeeee', hatch='///', edgecolor='#bbbbbb', label=f'Fewer than {cfg.minimum_training_trials} training trials'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .01), ncol=7, frameon=False)
    save(fig, output, 'temporal_prevalence', cfg)

    fig = plt.figure(figsize=(16, 11))
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e6e6e6')
    panels = []
    for c in range(4):
        left = .10 if c % 2 == 0 else .58
        bottom = .57 if c < 2 else .20
        for col, field, palette in [(0, 'ccf_acronym', REGION_COLORS), (1, 'label', CELL_COLORS)]:
            strip = fig.add_axes([left - .035 + col * .015, bottom, .008, .30])
            values = np.array([to_rgba(palette.get(v, '#bdbdbd')) for v in units.iloc[order][field]])[:, None]
            strip.imshow(values, aspect='auto', interpolation='nearest')
            strip.set(xticks=[], yticks=[])
            if col == 0:
                strip.set(yticks=[0, 99, 199, 317], yticklabels=[1, 100, 200, 318])
            for spine in strip.spines.values():
                spine.set_visible(False)
        ax = fig.add_axes([left, bottom, .37, .30])
        values = reliability[np.arange(10) * 4 + c].T[order]
        image = ax.imshow(values, aspect='auto', cmap=cmap, vmin=0, vmax=1, interpolation='nearest',
                          extent=[start, stop, len(units) + .5, .5])
        ax.set(title=names[c], yticks=[])
        panels.append(ax)
    bar = fig.colorbar(image, cax=fig.add_axes([.27, .095, .50, .018]), orientation='horizontal')
    bar.set_label('Overlap of response-family distributions in disjoint local trial halves')
    fig.suptitle('December 10 · Local reliability while allowing neurons to change responses\nSame neuron order across panels; gray = insufficient trials', fontsize=17)
    fig.supxlabel('Recording time (min)', y=.145)
    fig.supylabel('Neuron rank · original population figure order')
    palette = {**REGION_COLORS, **CELL_COLORS}
    fig.legend([Patch(color=color) for color in palette.values()], list(palette), loc='lower center', bbox_to_anchor=(.5, .005), ncol=5, frameon=False)
    save(fig, output, 'local_distribution_reliability', cfg)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout='constrained')
    for k, ax in enumerate(axes.flat):
        data = validation_curves[k]
        ax.axhline(0, color='#bbbbbb', lw=.8)
        ax.axvline(0, color='#bbbbbb', lw=.8)
        ax.plot(times, data['predicted'], color=colors[k], lw=2.4, label='Masked trial prediction')
        ax.plot(times, data['observed'], color='#222222', lw=1.7, label='Observed hidden bins')
        ax.fill_between(times, data['low'], data['high'], color='#777777', alpha=.18, linewidth=0)
        ax.set_title(f'R{k + 1}', color=colors[k])
    axes.flat[0].legend(frameon=False, fontsize=10)
    fig.suptitle(f'Do response families appear in held-out spikes?\n{held_count} held-out trials in supported local contexts; shading resamples recording-time blocks', fontsize=17)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Baseline-relative firing change / fixed neuron scale')
    save(fig, output, 'heldout_response_families', cfg)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True, layout='constrained')
    for k, ax in enumerate(axes.flat):
        data = validation_curves[k]
        ax.axhline(0, color='#bbbbbb', lw=.8)
        ax.axvline(0, color='#bbbbbb', lw=.8)
        ax.plot(times, data['predicted_residual'], color=colors[k], lw=2.3, label='Prediction − local predicted mean')
        ax.plot(times, data['observed_residual'], color='#222222', lw=1.6, label='Hidden spikes − local observed training mean')
        ax.set_title(f'R{k + 1}', color=colors[k])
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle('Response variation beyond each neuron’s local average\nSubtract the same neuron’s training mean for this time window and choice/outcome', fontsize=17)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Residual firing change / fixed neuron scale')
    save(fig, output, 'heldout_local_residuals', cfg)

    fig, ax = plt.subplots(figsize=(11, 5), layout='constrained')
    y = np.arange(len(comparisons))
    ax.barh(y, comparisons.improvement_percent, color=['#4477aa', '#228833', '#aa3377'])
    ax.errorbar(comparisons.improvement_percent, y,
                xerr=np.stack([np.maximum(0, comparisons.improvement_percent - comparisons.low),
                                np.maximum(0, comparisons.high - comparisons.improvement_percent)]),
                fmt='none', color='#222222', capsize=4)
    ax.axvline(0, color='#555555', lw=1)
    ax.set(yticks=y, yticklabels=['Local response vs fixed condition response', 'Trial response vs local average',
                                'Trial response vs fixed condition response'],
           xlabel='Held-out hidden-bin error reduction (%)', title='Does allowing temporal variation improve prediction?\n95% paired time-block bootstrap intervals')
    ax.invert_yaxis()
    save(fig, output, 'heldout_temporal_validation', cfg)

    fig, axes = plt.subplots(len(examples), 3, figsize=(16, 3.3 * len(examples)), layout='constrained')
    for row, example in enumerate(examples):
        u, a, b = example['neuron_index'], example['early_cell'], example['late_cell']
        axes[row, 1].sharey(axes[row, 0])
        for col, cell in enumerate([a, b]):
            segment = cell // 4
            ax = axes[row, col]
            ax.plot(times, local_pred[cell, u], color='#4477aa', lw=2, label='Training prediction mean')
            ax.plot(times, local_held[cell, u], color='#222222', marker='.', ms=3, lw=1, label='Held-out hidden-bin mean')
            ax.set_title(f'Unit {example["unit_id"]} · {example["condition"].replace("_", " ")}\n'
                         f'{start + segment * width:.1f}–{start + (segment + 1) * width:.1f} min · '
                         f'{cells.iloc[cell].training_trials} train / {cells.iloc[cell].heldout_trials} held out', fontsize=10)
        ax = axes[row, 2]
        ax.plot(times, local_pred[b, u] - local_pred[a, u], color='#aa3377', lw=2, label='Predicted change')
        ax.plot(times, local_held[b, u] - local_held[a, u], color='#222222', marker='.', ms=3, lw=1, label='Observed change')
        ax.set_title('Later minus earlier response', fontsize=11)
        for ax in axes[row]:
            ax.axhline(0, color='#bbbbbb', lw=.8)
            ax.axvline(0, color='#bbbbbb', lw=.8)
    axes[0, 0].legend(fontsize=9, frameon=False)
    axes[0, 2].legend(fontsize=9, frameon=False)
    fig.suptitle('Same neuron, same choice/outcome, different recording periods\nContrasts selected by training prediction changes; observed curves use held-out hidden bins only', fontsize=17)
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Scaled firing change')
    save(fig, output, 'individual_temporal_changes', cfg)

    eligible = cells[cells.eligible]
    sections = [('temporal_prevalence', 'When response families occur'),
                ('temporal_prevalence_pooled', 'When response families occur · all trials pooled'),
                ('response_family_sequences', 'Neuron response-family sequences across all trials'),
                ('local_distribution_reliability', 'Local split-half reliability'),
                ('heldout_response_families', 'Response families in held-out spikes'),
                ('heldout_local_residuals', 'Variation beyond local neuron averages'),
                ('heldout_temporal_validation', 'Quantitative validation of temporal variation'),
                ('individual_temporal_changes', 'Individual-neuron changes')]
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>Local response validation</title>
<style>body{font:16px system-ui;max-width:1500px;margin:32px auto;padding:0 24px;color:#172033}img{width:100%}p{line-height:1.6}td,th{padding:7px;border:1px solid #ddd}table{border-collapse:collapse}a{margin-right:16px}</style>
<h1>December 10 · Local response validation with temporal variation preserved</h1>'''
    + f'<p>{len(eligible)} time-by-condition cells meet the minimum of {cfg.minimum_training_trials} training trials. '
    f'{eligible.heldout_trials.sum()} held-out trials fall in these cells. Local windows are the ten existing recording segments, about 7.5 minutes each. '
    'Local validation separates choice and outcome. Unsupported cells are missing data, not zero prevalence. '
    'The additional pooled prevalence figure includes all training and held-out trials, across all choices and outcomes.</p>'
    '<p>The trained model and six original response templates stay fixed. Every neuron–trial prediction gets its nearest template label, '
    'without imposing minimum family counts or stable neuron identities. A neuron may use multiple response families within the same local window. '
    'This validates those reference descriptions locally; it does not refit clusters or establish six natural response classes.</p>'
    f'<p>For each supported cell, training trials are greedily paired by squared distance using recording time / {cfg.pair_time_scale_minutes} minutes '
    f'and bout duration / {cfg.pair_duration_scale_seconds} seconds. Each of {cfg.split_repeats} repetitions assigns one member of every pair to each half. '
    'Halves contain disjoint trials, every supported cell is retained, and at most one odd trial is unused for the split comparison. '
    'The comparison is between each neuron’s six-family frequency distributions, using overlap = 1 − half their absolute difference summed across families. '
    'Perfect overlap allows both halves to contain a mixture of response types. This is a descriptive finite-sample measure conditional on a model trained on these trials, '
    'not an independent network-generalization test. A high overlap dominated by R1 does not establish precise timing reliability.</p>'
    '<p>The separate held-out check assigns response families using masked predictions and examines only hidden target bins. '
    'All comparison means come from training trials. The time-varying local prediction is compared with the same neuron’s session-wide choice/outcome prediction; '
    'the full trial decoder is then compared with the local prediction. Thus genuine temporal changes and within-window trial variation can improve the score. '
    'Intervals resample the ten recording-time segments. Held-out trials previously selected the model checkpoint.</p>'
    '<p>For the residual figure, predicted responses have their training local predicted mean removed, while observed hidden spikes have their training local observed mean removed. '
    'These matched neuron/time/condition references reduce mixing of stable between-neuron differences into the response-family comparison. '
    'Individual-neuron contrasts are selected by training predicted change and held-out trial availability, without selecting on observed validation effects. '
    'Sparse held-out local means can be noisy or missing in some bins; no smoothing or imputation is used.</p>'
    + comparisons.to_html(index=False, float_format=lambda v: f'{v:.3f}')
    + '<p><a href="neuron_local_distributions.csv">Every neuron’s local distributions</a>'
      '<a href="neuron_temporal_distribution_changes.csv">Changes between periods</a>'
      '<a href="local_cells.csv">Trial support</a><a href="heldout_unit_scores.csv">Per-neuron prediction errors</a></p>'
    + ''.join(f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>' for name, title in sections))
