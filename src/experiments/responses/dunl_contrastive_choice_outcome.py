"""Hemisphere-aligned raw test PSTHs for the fixed contrastive neuron groups."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.experiments.responses.dunl_contrastive_group_profiles import load_profiles


CONDITIONS = [
    ('Ipsilateral · reward', '#198c85', '-'),
    ('Contralateral · reward', '#8a4ca6', '-'),
    ('Ipsilateral · omission', '#198c85', '--'),
    ('Contralateral · omission', '#8a4ca6', '--'),
]


def align_conditions(curves, right_hemisphere):
    """Map omission L/R, reward L/R to reward ipsi/contra, omission ipsi/contra."""
    side = np.asarray(right_hemisphere, dtype=int)
    order = np.column_stack([2+side, 3-side, side, 1-side])
    return curves[np.arange(len(curves))[:, None], order], order


def plot_heatmaps(frame, smooth, times, output, cfg):
    groups = list(frame.groupby('group'))
    fig, axes = plt.subplots(len(groups), 4, figsize=(12.5, 18.5))
    palette = plt.get_cmap('tab10')
    ordering = []
    post = times >= 0
    for row, (group, part) in enumerate(groups):
        indices = part.index.to_numpy()
        pooled = smooth[indices].mean(1)
        modulation = pooled[:, post] - pooled[:, times < 0].mean(1)[:, None]
        latency = times[post][np.abs(modulation).argmax(1)]
        order = np.lexsort((part.unit_index.to_numpy(), latency))
        values = smooth[indices[order]]
        vmax = max(1., float(np.ceil(np.quantile(values, .99))))
        for rank, offset in enumerate(order, start=1):
            ordering.append(dict(group=int(group), row=rank,
                unit_index=int(part.iloc[offset].unit_index),
                global_unit_id=part.iloc[offset].global_unit_id,
                modulation_latency_s=float(latency[offset]), vmax_hz=vmax))
        for col, (label, _, _) in enumerate(CONDITIONS):
            axis = axes[row, col]
            im = axis.imshow(values[:, col], cmap='magma', vmin=0, vmax=vmax,
                origin='upper', interpolation='nearest', aspect='auto',
                extent=(cfg.window_s[0], cfg.window_s[1], len(part)+.5, .5))
            axis.axvline(0, color='white', lw=.65, ls=':', alpha=.8)
            axis.set_xticks([0, 1, 2, 3, 4, 5])
            axis.tick_params(length=2, labelsize=8)
            if row == 0:
                axis.set_title(label, fontsize=11, pad=10)
            if row != len(groups)-1:
                axis.set_xticklabels([])
            else:
                axis.set_xlabel('Time from go cue (s)', fontsize=10)
            if col == 0:
                axis.set_yticks([1, len(part)])
                axis.set_ylabel(f'Group {group}\nNeurons (n={len(part)})',
                    fontsize=9, color=palette((group-1) % 10))
            else:
                axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        cax = fig.add_axes([.927, .955-(row+1)*(.91/len(groups))+.012, .009, .064])
        bar = fig.colorbar(im, cax=cax, extend='max', ticks=[0, vmax/2, vmax])
        bar.ax.tick_params(labelsize=8, length=2)
        bar.set_label('Hz', fontsize=9, labelpad=3)
        bar.outline.set_visible(False)
    fig.subplots_adjust(left=.09, right=.915, top=.955, bottom=.045, wspace=.055, hspace=.15)
    fig.savefig(output/'group_choice_outcome_heatmaps.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(ordering).to_csv(output/'heatmap_neuron_order.csv', index=False)


def run(cfg):
    frame, curves, times, support = load_profiles(cfg)
    units = pd.read_csv(resolve(cfg.source)/'units.csv').set_index('global_unit_id').loc[frame.global_unit_id]
    firing_cfg = OmegaConf.load(resolve(cfg.firing_source)/'config.yaml')
    midline = float(firing_cfg.ccf_ml_midline_um)
    ml = units.ccf_ml.to_numpy()
    if not np.isfinite(ml).all() or (ml == midline).any():
        raise ValueError('Ipsilateral mapping requires unambiguous hemisphere for every unit')
    right = ml > midline
    frame['hemisphere'] = np.where(right, 'Right', 'Left')
    stored = pd.read_csv(resolve(cfg.firing_source)/'unit_firing_metrics.csv').set_index('global_unit_id')
    np.testing.assert_array_equal(frame.hemisphere, stored.loc[frame.global_unit_id, 'hemisphere'])
    aligned, order = align_conditions(curves, right)
    # Side remapping must preserve each unit's full set of four response curves.
    np.testing.assert_allclose(aligned.sum(1), curves.sum(1))
    counts = frame[[f'test_condition_{i}_trials' for i in range(4)]].to_numpy()
    counts = np.take_along_axis(counts, order, axis=1)
    smooth = gaussian_filter1d(aligned, cfg.curve_smoothing_s/cfg.bin_size_s, axis=-1)
    output = resolve(cfg.output)/'choice_outcome'
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(aligned.reshape(-1, len(times)), columns=[f'{t:.3f}' for t in times])
    for column in ['unit_index', 'global_unit_id', 'group', 'hemisphere', 'animal', 'decoder_label']:
        table[column] = np.repeat(frame[column].to_numpy(), 4)
    table['condition'] = np.tile([c[0] for c in CONDITIONS], len(frame))
    table['trials'] = counts.reshape(-1)
    table.to_csv(output/'unit_choice_outcome_psth_hz.csv', index=False)
    rows = []
    for group, part in frame.groupby('group'):
        indices = part.index.to_numpy()
        for condition, (label, _, _) in enumerate(CONDITIONS):
            mean = aligned[indices, condition].mean(0)
            rows.extend(dict(group=int(group), condition=label, time_s=float(t), mean_hz=float(v),
                units=len(part)) for t, v in zip(times, mean))
    pd.DataFrame(rows).to_csv(output/'group_choice_outcome_psth_hz.csv', index=False)
    support.to_csv(output/'source_support.csv', index=False)
    cfg.resolved.laterality = dict(ccf_ml_midline_um=midline, left_units=int((~right).sum()),
        right_units=int(right.sum()), definition='Ipsilateral choice is on the same side as unit CCF hemisphere')
    cfg.resolved.psth_display = 'Raw original test spikes; 50-ms bins; Gaussian sigma 100 ms; equal unit weight; independent panel rate axes; no baseline subtraction'
    cfg.resolved.heatmaps = dict(rows='Individual neurons, condition-averaged test firing rate',
        order='Latency of largest absolute deviation from pre-cue mean, pooled equally over four conditions; identical order across columns',
        color_scale='Hz, zero to group-specific 99th percentile across all four conditions; upper values saturated; no normalization')
    OmegaConf.save(cfg, output/'config.yaml')
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.spines.top': False,
        'axes.spines.right': False, 'savefig.dpi': 190})
    plot_heatmaps(frame, smooth, times, output, cfg)
    for scope, subset in [('all_units', frame), ('single_units', frame[frame.decoder_label.eq('sua')])]:
        fig, axes = plt.subplots(2, 5, figsize=(14.5, 6.0))
        for axis, (group, part) in zip(axes.flat, subset.groupby('group')):
            for condition, (label, color, line) in enumerate(CONDITIONS):
                axis.plot(times, smooth[part.index.to_numpy(), condition].mean(0),
                    color=color, ls=line, lw=1.8, label=label)
            axis.axvline(0, color='#999999', lw=.8, ls=':')
            axis.set(title=f'Group {group} · n={len(part)}', xlim=(-.5, 5), ylim=(0, None),
                xticks=[0, 1, 2, 3, 4, 5], ylabel='Rate (Hz)')
            axis.title.set_color(plt.get_cmap('tab10')((group-1) % 10))
            axis.grid(axis='y', alpha=.14, lw=.6)
        for axis in axes[-1]:
            axis.set_xlabel('Time from go cue (s)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(.5, .99))
        fig.subplots_adjust(left=.05, right=.99, bottom=.09, top=.88, hspace=.34, wspace=.34)
        fig.savefig(output/f'group_choice_outcome_{scope}.png')
        plt.close(fig)
    print(f'Saved choice × outcome PSTHs: {output}', flush=True)
