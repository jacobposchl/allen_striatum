"""Recolor saved condition-wise UMAPs by correlated units and population timing shifts."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials


CONDITIONS = ['left_reward', 'left_omission', 'right_reward', 'right_omission']


def run(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    source, timing, output = Path(cfg.source), Path(cfg.timing_source), Path(cfg.output)
    frame = pd.read_csv(source / 'trial_neuron_umap_coordinates.csv')
    original_xy = frame[['umap_1', 'umap_2']].to_numpy(copy=True)
    saved = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(cfg.units).set_index('id')
    trials = pd.read_csv(timing / 'trials.csv')
    transitions = pd.read_csv(timing / 'reward_probability_alignment/trial_transition_metrics.csv')
    pairs = pd.read_csv(timing / 'pairwise_correlations/pairwise_correlations.csv')
    if frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Duplicate neuron-trial UMAP points')
    if not np.isfinite(original_xy).all() or not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Invalid original UMAP points')
    with Recording(saved.recording) as recording:
        audited, _ = audit_trials(recording)
    mapping = audited.loc[trials.trial_index]
    expected = np.where(mapping.animal_response.eq(0), 'left', 'right')
    expected = np.char.add(expected, np.where(mapping.rewarded, '_reward', '_omission'))
    np.testing.assert_array_equal(expected, trials.condition)
    trials['stored_trial_index'] = mapping.stored_trial_index.to_numpy()
    canonical = audited.set_index('stored_trial_index').loc[frame.stored_trial_index]
    np.testing.assert_allclose(canonical.goCue_start_time, frame.cue_time_s)
    expected = np.char.add(np.where(canonical.animal_response.eq(0), 'left', 'right'),
                          np.where(canonical.rewarded, '_reward', '_omission'))
    np.testing.assert_array_equal(expected, frame.condition)

    # Rank once across onset and offset, without selecting on UMAP appearance.
    selected = (pairs[pairs.mean_r.gt(0) & pairs.q_by.lt(.05)]
                .sort_values(['q_by', 'p_shift', 'unit_a', 'unit_b'])
                .drop_duplicates(['unit_a', 'unit_b']).head(int(cfg.pair_count)).copy())
    if len(selected) != int(cfg.pair_count):
        raise ValueError('Not enough significant pairs')
    for side in ['a', 'b']:
        for field in ['ccf_acronym', 'label', 'decoder_label']:
            selected[f'{field}_{side}'] = selected[f'unit_{side}'].map(units[field])
    selected['column'] = np.arange(1, len(selected) + 1)
    selected_ids = np.unique(selected[['unit_a', 'unit_b']])
    if not np.isin(selected_ids, frame.unit_id).all():
        raise ValueError('A selected neuron is absent from the saved UMAP')

    by_original = trials.set_index('trial_index')
    for endpoint in ['from', 'to']:
        rows = by_original.loc[transitions[f'{endpoint}_original_trial']]
        np.testing.assert_array_equal(rows.condition, transitions.condition)
        np.testing.assert_array_equal(rows.condition_trial, transitions[f'{endpoint}_condition_trial'])
        transitions[f'{endpoint}_stored_trial_index'] = rows.stored_trial_index.to_numpy()
    transitions['selected'] = False
    summaries = []
    for (condition, event), part in transitions.groupby(['condition', 'event']):
        threshold = part.fraction_shifting_200ms.quantile(float(cfg.band_quantile))
        keep = part.fraction_shifting_200ms.ge(threshold)
        transitions.loc[part.index, 'selected'] = keep
        transitions.loc[part.index, 'threshold'] = threshold
        available = frame.loc[frame.condition.eq(condition), 'stored_trial_index'].unique()
        present = part.to_stored_trial_index.isin(available)
        transitions.loc[part.index, 'present_in_umap'] = present
        summaries.append(dict(condition=condition, event=event, threshold=threshold,
                              selected_transitions=int(keep.sum()),
                              selected_present_in_umap=int((keep & present).sum()),
                              selected_missing_from_umap=int((keep & ~present).sum())))
    summaries = pd.DataFrame(summaries)
    for event in ['onset', 'offset']:
        subset = transitions[transitions.event.eq(event)]
        if subset.to_stored_trial_index.duplicated().any():
            raise ValueError('Duplicate transition target trial')
        indexed = subset.set_index('to_stored_trial_index')
        frame[f'{event}_shift_fraction'] = frame.stored_trial_index.map(indexed.fraction_shifting_200ms)
        frame[f'{event}_band'] = frame.stored_trial_index.map(indexed.selected).eq(True)

    output.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output / 'selected_pairs.csv', index=False)
    transitions.to_csv(output / 'band_trial_selection.csv', index=False)
    summaries.to_csv(output / 'band_coverage.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    colors = ['#0072b2', '#d55e00']
    norm = Normalize(0, np.ceil(frame.cue_time_s.max() / 900) * 15)
    cmap = matplotlib.colormaps['turbo']
    fig = plt.figure(figsize=tuple(cfg.figure_size))
    grid = fig.add_gridspec(5, 5, height_ratios=[.32, 1, 1, 1, 1],
                           left=.055, right=.985, bottom=.055, top=.92,
                           hspace=.13, wspace=.11)
    for column, pair in enumerate(selected.itertuples()):
        header = fig.add_subplot(grid[0, column]); header.axis('off')
        header.set_title(f'Units {pair.unit_a} & {pair.unit_b}', fontsize=15, pad=13)
        handles = []
        for side, color in zip(['a', 'b'], colors):
            name = (f'{getattr(pair, "unit_" + side)} · {getattr(pair, "ccf_acronym_" + side)} · '
                    f'{getattr(pair, "label_" + side)} · {getattr(pair, "decoder_label_" + side).upper()}')
            handles.append(Line2D([], [], marker='o', ls='', color=color, label=name, markersize=6))
        header.legend(handles=handles, loc='upper center', fontsize=9, frameon=False)
        header.text(.5, -.01, f'{pair.event.title()} timing: r = {pair.mean_r:.2f}, BY q = {pair.q_by:.4f}',
                    ha='center', va='bottom', transform=header.transAxes, fontsize=9)
    for column, event in enumerate(['onset', 'offset'], start=3):
        header = fig.add_subplot(grid[0, column]); header.axis('off')
        header.set_title(f'{event.title()} timing bands', fontsize=15, pad=13)
        header.text(.5, .82, 'Highlighted trials: recording time (min)', ha='center', fontsize=9)
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                           cax=header.inset_axes([.06, .32, .88, .24]), orientation='horizontal')
        bar.set_ticks(np.arange(0, norm.vmax + 1, 15)); bar.ax.tick_params(labelsize=9)
        header.text(.5, -.01, 'Strongest 10% of population timing shifts', ha='center', fontsize=9)

    counts = []
    for row, condition in enumerate(CONDITIONS, start=1):
        part = frame[frame.condition.eq(condition)]
        low = part[['umap_1', 'umap_2']].min().to_numpy()
        high = part[['umap_1', 'umap_2']].max().to_numpy()
        padding = .05 * (high - low)
        for column in range(5):
            ax = fig.add_subplot(grid[row, column])
            ax.scatter(part.umap_1, part.umap_2, c='#d7dadd', s=1.6, alpha=.45, linewidths=0)
            if column < 3:
                pair = selected.iloc[column]
                highlight = part[part.unit_id.isin([pair.unit_a, pair.unit_b])]
                highlight = highlight.sample(frac=1, random_state=int(cfg.seed))
                color = np.where(highlight.unit_id.eq(pair.unit_a), colors[0], colors[1])
                ax.scatter(highlight.umap_1, highlight.umap_2, c=color, s=13, alpha=.9,
                           linewidths=.15, edgecolors='white')
                counts.append(dict(condition=condition, unit_a=pair.unit_a, unit_b=pair.unit_b,
                                   points_a=int(highlight.unit_id.eq(pair.unit_a).sum()),
                                   points_b=int(highlight.unit_id.eq(pair.unit_b).sum())))
            else:
                event = ['onset', 'offset'][column - 3]
                highlight = part[part[f'{event}_band']].sample(frac=1, random_state=int(cfg.seed))
                ax.scatter(highlight.umap_1, highlight.umap_2, c=highlight.cue_time_s / 60,
                           cmap=cmap, norm=norm, s=4, alpha=.85, linewidths=0)
                coverage = summaries[summaries.condition.eq(condition) & summaries.event.eq(event)].iloc[0]
                ax.text(.02, .98, f'{coverage.selected_present_in_umap}/{coverage.selected_transitions} selected trials shown',
                        ha='left', va='top', transform=ax.transAxes, fontsize=9, color='#444')
            ax.set(xlim=(low[0] - padding[0], high[0] + padding[0]),
                   ylim=(low[1] - padding[1], high[1] + padding[1]), xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['bottom', 'left']].set_color('#aaa')
            if column == 0:
                ax.set_ylabel(condition.replace('_', ' · ').upper(), fontsize=12, labelpad=13)
    pd.DataFrame(counts).to_csv(output / 'highlight_point_counts.csv', index=False)
    fig.suptitle('December 10 · Correlated neurons and shared timing bands', fontsize=23, y=.984)
    fig.text(.5, .953, 'Original NuCLR UMAPs · Four choice/outcome conditions · Identical coordinates across columns',
             ha='center', fontsize=13)
    fig.text(.055, .021,
             'One point = neuron × trial. Gray = other points. Bands mark five-trial window centers after large population shifts.\n'
             'Each row has its own UMAP fit; positions are comparable across columns within a row, not between rows.', fontsize=10)
    fig.savefig(output / 'correlated_pairs_and_timing_bands_umap.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], original_xy)
    plot_band_selection(transitions, output, int(cfg.dpi))
    (output / 'methods.txt').write_text(
        f'Original coordinates: {source}/trial_neuron_umap_coordinates.csv\n'
        'All coordinates and original neuron-trial selection are unchanged. Separate UMAP fit per condition; '
        'no new encoder pass, UMAP fit, pooling, or trial imputation.\n'
        'Pair selection: positive BY q < 0.05 in prior population peak-timing analysis; rank by q, then raw '
        'surrogate p, then unit IDs, across onset and offset. Deduplicate pairs before taking the first three. '
        'Tied q values can occur. Pair significance is pooled across conditions, not a separate significance '
        'claim for each displayed row. Two colors identify the individual neurons. SUA/MUA are recorded decoder labels.\n'
        'Bands use the existing trial_transition_metrics.csv: among neurons with defined peaks in both '
        'adjacent full five-trial same-condition windows, fraction shifting at least 200 ms in either direction. '
        f'Select scores at or above quantile {cfg.band_quantile} separately per condition/event; include ties. '
        'These are exploratory candidate bands, not significant event detections, and the score does not require '
        'all neurons to move in the same direction. Map each transition to the center trial of its later window '
        '(to_original_trial), then through audited stored_trial_index to the UMAP. The score describes a window '
        'transition, not an isolated trial response; its union spans six same-condition trials. Colors show cue '
        'time in minutes, with one shared scale for both event types and all conditions.\n'
        'The original UMAP omits some trials and zero-spike neuron-trial windows. Missing selected trials are '
        'reported in band_coverage.csv and panel annotations; no replacement points are added. The companion '
        'band_selection_timeline.png shows scores, thresholds, and selected centers, with crosses for missing '
        'UMAP trials. This visualization does not test embedding-space enrichment or independence from rate.\n')
    print(selected[['event', 'unit_a', 'unit_b', 'mean_r', 'q_by']].to_string(index=False))
    print(summaries.to_string(index=False))
    print(f'Saved {output / "correlated_pairs_and_timing_bands_umap.png"}', flush=True)


def plot_band_selection(transitions, output, dpi):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 2, figsize=(14, 10), sharey=True)
    for row, condition in enumerate(CONDITIONS):
        for column, event in enumerate(['onset', 'offset']):
            ax = axes[row, column]
            part = transitions[transitions.condition.eq(condition) & transitions.event.eq(event)]
            x, y = part.to_condition_trial, part.fraction_shifting_200ms
            ax.plot(x, y, c='#999', lw=1)
            ax.axhline(part.threshold.iloc[0], color='#555', ls='--', lw=.8)
            chosen = part[part.selected]
            present = chosen.present_in_umap.eq(True)
            ax.scatter(chosen.loc[present, 'to_condition_trial'], chosen.loc[present, 'fraction_shifting_200ms'],
                       color='#0072b2', s=20, label='Selected; shown in UMAP')
            ax.scatter(chosen.loc[~present, 'to_condition_trial'], chosen.loc[~present, 'fraction_shifting_200ms'],
                       color='#d55e00', marker='x', s=28, label='Selected; absent from original UMAP')
            ax.set_title(f'{condition.replace("_", " · ").title()} — {event}', fontsize=11)
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.supxlabel('Trial number within condition (center of later five-trial window)')
    fig.supylabel('Fraction of neurons with peak-time shift ≥200 ms')
    fig.suptitle('Candidate timing bands highlighted in the UMAP', fontsize=17)
    fig.tight_layout(rect=[.02, .02, 1, .96])
    fig.savefig(output / 'band_selection_timeline.png', dpi=dpi, facecolor='white')
    plt.close(fig)
