"""Color original neuron-trial UMAP coordinates by local bout-relative peak latency."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.task import audit_trials


def run(cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    source, timing, output = Path(cfg.source), Path(cfg.timing_source), Path(cfg.output)
    frame = pd.read_csv(source / 'trial_neuron_umap_coordinates.csv')
    original_xy = frame[['umap_1', 'umap_2']].to_numpy(copy=True)
    source_cfg = OmegaConf.load(source / 'config.yaml')
    timing_cfg = OmegaConf.load(timing / 'config.yaml')
    if source_cfg.recording != timing_cfg.recording:
        raise ValueError('UMAP and peak timing refer to different recordings')
    trials = pd.read_csv(timing / 'trials.csv')
    with np.load(timing / 'cache/peak_timing.npz') as cache:
        latency = cache['latency_s']
        boundary = cache['boundary_peak']
        conditions, events = cache['conditions'], cache['event_types']
        unit_ids, trial_counts = cache['unit_ids'], cache['trial_counts']
    with Recording(source_cfg.recording) as recording:
        audited, _ = audit_trials(recording)
    trials['stored_trial_index'] = audited.loc[trials.trial_index, 'stored_trial_index'].to_numpy()
    if trials.stored_trial_index.duplicated().any() or frame.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Trial and neuron-trial identifiers must be unique')
    canonical = audited.set_index('stored_trial_index').loc[frame.stored_trial_index]
    np.testing.assert_allclose(canonical.goCue_start_time, frame.cue_time_s)
    labels = np.char.add(np.where(canonical.animal_response.eq(0), 'left', 'right'),
                        np.where(canonical.rewarded, '_reward', '_omission'))
    np.testing.assert_array_equal(labels, frame.condition)
    if not np.isfinite(original_xy).all() or not frame.cue_window_spike_count.gt(0).all():
        raise ValueError('Original UMAP must contain finite coordinates and active windows')
    joined = frame.merge(trials[['stored_trial_index', 'condition', 'condition_trial']],
                         on=['stored_trial_index', 'condition'], how='left', validate='many_to_one', sort=False)
    np.testing.assert_array_equal(joined[['umap_1', 'umap_2']], original_xy)
    frame = joined
    neuron_index = pd.Index(unit_ids).get_indexer(frame.unit_id)
    condition_index = pd.Index(conditions).get_indexer(frame.condition)
    if (neuron_index < 0).any() or (condition_index < 0).any():
        raise ValueError('UMAP contains a unit or condition missing from timing cache')
    for index, condition in enumerate(conditions):
        np.testing.assert_array_equal(trials.loc[trials.condition.eq(condition), 'condition_trial'],
                                      np.arange(1, trial_counts[index] + 1))
    mapped = frame.condition_trial.notna().to_numpy()
    trial_index = frame.condition_trial.fillna(1).to_numpy(dtype=int) - 1
    for event_index, event in enumerate(events):
        values = np.full(len(frame), np.nan)
        values[mapped] = latency[condition_index[mapped], neuron_index[mapped], trial_index[mapped], event_index]
        frame[f'{event}_peak_s'] = values
        flags = np.zeros(len(frame), bool)
        flags[mapped] = boundary[condition_index[mapped], neuron_index[mapped], trial_index[mapped], event_index]
        frame[f'{event}_boundary_peak'] = flags
        finite = np.isfinite(values)
        if np.any(values[finite] < timing_cfg.response_start_s) or np.any(values[finite] > timing_cfg.response_stop_s):
            raise ValueError('Peak latency outside configured search interval')
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'neuron_trial_peak_colors.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    row_conditions = ['left_reward', 'left_omission', 'right_reward', 'right_omission']
    fig, axes = plt.subplots(4, 2, figsize=tuple(cfg.figure_size))
    fig.subplots_adjust(left=.10, right=.97, top=.855, bottom=.07, hspace=.12, wspace=.10)
    norm = Normalize(float(timing_cfg.response_start_s), float(timing_cfg.response_stop_s))
    cmap = matplotlib.colormaps[str(cfg.colormap)]
    counts = []
    for row, condition in enumerate(row_conditions):
        part = frame[frame.condition.eq(condition)].sample(frac=1, random_state=int(cfg.seed))
        xy = part[['umap_1', 'umap_2']].to_numpy()
        low, high = xy.min(0), xy.max(0)
        padding = (high - low) * .05
        for column, event in enumerate(['onset', 'offset']):
            ax = axes[row, column]
            valid = np.isfinite(part[f'{event}_peak_s'])
            ax.scatter(part.loc[~valid, 'umap_1'], part.loc[~valid, 'umap_2'],
                       color='#bdbdbd', s=float(cfg.point_size), alpha=.35, linewidths=0)
            ax.scatter(part.loc[valid, 'umap_1'], part.loc[valid, 'umap_2'],
                       c=part.loc[valid, f'{event}_peak_s'], cmap=cmap, norm=norm,
                       s=float(cfg.point_size), alpha=.9, linewidths=0)
            ax.set(xticks=[], yticks=[], xlim=(low[0] - padding[0], high[0] + padding[0]),
                   ylim=(low[1] - padding[1], high[1] + padding[1]))
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines[['bottom', 'left']].set_color('#aaa')
            ax.text(.02, .98, f'{valid.mean():.1%} of points have a defined peak', transform=ax.transAxes,
                    va='top', fontsize=9, color='#555')
            if column == 0:
                ax.set_ylabel(condition.replace('_', ' · ').upper(), fontsize=12, labelpad=16)
            if row == 0:
                ax.set_title(f'Peak relative to bout {event}', fontsize=16, pad=15)
            counts.append(dict(condition=condition, event=event, points=len(part), defined=int(valid.sum()),
                               undefined=int((~valid).sum()), missing_trial=int(part.condition_trial.isna().sum()),
                               boundary_peaks=int(part[f'{event}_boundary_peak'].sum())))
    bar_ax = fig.add_axes([.24, .905, .60, .014])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax, orientation='horizontal')
    bar.set_ticks([-.5, -.25, 0, .25, .5])
    bar.set_label('Peak firing time relative to bout event (s) · blue: before · red: after', fontsize=11)
    fig.suptitle('December 10 · Neuron–trial embeddings colored by peak timing', fontsize=19, y=.982)
    fig.text(.535, .949, 'Original NuCLR UMAP coordinates · Five-trial peak estimates · Shared linear color scale',
             ha='center', fontsize=11)
    fig.text(.10, .025,
             'One point = neuron × trial. Gray = undefined peak or unavailable trial. No z-scoring.\n'
             'Separate UMAP fit per row; compare onset and offset within each row.', fontsize=10, linespacing=1.6)
    fig.savefig(output / 'onset_offset_peak_latency_umap.png', dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    summary = pd.DataFrame(counts)
    summary.to_csv(output / 'peak_color_coverage.csv', index=False)
    (output / 'methods.txt').write_text(
        f'UMAP source: {source}/trial_neuron_umap_coordinates.csv\n'
        f'Peak source: {timing}/cache/peak_timing.npz\n'
        'Reuse every saved coordinate and the original active neuron-trial selection. No UMAP refit or '
        'embedding pooling. Map timing trial_index through audited stored_trial_index; join by condition '
        'and stored trial ID, then index the cache by unit ID, condition and 1-based condition_trial minus one. '
        'Validate cue time, condition labels, unique keys, cache trial counts and unchanged coordinates.\n'
        'Color is firing-rate peak latency, not firing magnitude or embedding-change magnitude. '
        f'Existing timing uses {timing_cfg.bin_size_s:g}-s bins, Gaussian sigma {timing_cfg.smooth_sigma_s:g} s, '
        f'and centered {timing_cfg.rolling_trials}-trial averages within choice/outcome. '
        f'At recording edges these truncate to at least {timing_cfg.minimum_trials} trials. '
        'Multiple bouts within a trial are averaged before trial averaging. '
        f'Peak search interval is [{timing_cfg.response_start_s:g}, {timing_cfg.response_stop_s:g}] s; '
        'contiguous tied maxima use their midpoint. Flat curves or separated tied maxima are undefined. '
        'Boundary peaks are retained, as in the existing timing heatmaps; their flags are saved in the CSV.\n'
        'A point is a cue-window embedding (-0.5 to +3 s), colored using its local bout-relative response '
        'estimate; this is not a new bout-aligned embedding or an unsmoothed single-trial peak. '
        'Both panels use the same linear seconds scale without z-scoring. Undefined or unmatched values '
        'are gray and are never assigned zero. Original point selection is preserved. Different rows '
        'have independently fitted UMAPs; cross-row coordinate distances are not meaningful.\n')
    print(summary.to_string(index=False))
    print(f'Saved {output / "onset_offset_peak_latency_umap.png"}')
