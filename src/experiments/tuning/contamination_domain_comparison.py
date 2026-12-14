"""Recompute identical ISI metrics on two explicitly defined observation domains."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect, merge
from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.tuning.contamination_timecourse import interval_events
from src.experiments.tuning.unit_filter_attrition import qc_components


def plot_comparison(frame, cutoff, output):
    plotted = frame.loc[frame.evaluable]
    x, y = plotted.behavior_isi_ratio, plotted.combined_isi_ratio
    upper = 10**np.ceil(np.log10(max(x.max(), y.max(), 1)))
    fig, ax = plt.subplots(figsize=(9, 8), layout='constrained')
    for label, color in [('D1', '#cc873f'), ('D2', '#4387b4')]:
        group = plotted.loc[plotted.label.eq(label)]
        ax.scatter(group.behavior_isi_ratio, group.combined_isi_ratio,
                   color=color, s=35, alpha=.7, edgecolor='white', linewidth=.35,
                   label=f'{label} (n={len(group)})', zorder=3)
    ax.set_xscale('symlog', linthresh=.1, linscale=.5)
    ax.set_yscale('symlog', linthresh=.1, linscale=.5)
    ax.plot([0, upper], [0, upper], color='#aaa', linestyle=':', lw=1.2,
            label='Equal ratios', zorder=1)
    ax.axvline(cutoff, color='#444', linestyle='--', lw=1.2, zorder=2)
    ax.axhline(cutoff, color='#444', linestyle='--', lw=1.2,
               label=f'Cutoff = {cutoff:g}', zorder=2)
    ticks = [0, .1, .5, 1, 10, 100, 1000]
    ticks = [t for t in ticks if t <= upper]
    ax.set_xticks(ticks, [f'{t:g}' for t in ticks])
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
    ax.set(xlim=(-.012, upper*1.15), ylim=(-.012, upper*1.15),
           xlabel='Behavior domain',
           ylabel='Behavior & optotagging domain',
           title='ISI violation ratio')
    ax.set_aspect('equal', adjustable='box')
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(15)
    ax.legend(loc='lower right', frameon=False, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output/'behavior_vs_behavior_opto_isi_ratio.png', dpi=200)
    plt.close(fig)


def run(cfg):
    filters = load_unit_filters(cfg.unit_filters)
    threshold, cutoff = float(cfg.isi_threshold_seconds), float(cfg.ratio_cutoff)
    if threshold <= 0 or cutoff <= 0:
        raise ValueError('ISI threshold and ratio cutoff must be positive')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            units = recording.units
            metric, failures = qc_components(units)
            keep = (unit_filter_mask(units, filters) & units.label.isin(cfg.tagged_labels)
                    & units.ccf_acronym.isin(cfg.regions) & failures['contamination'])
            selected = units.loc[keep]
            if selected.empty:
                continue
            observed = intersect(recording.intervals('full'), recording._interval('spikes/domain'))
            behavior = intersect(observed, recording.intervals('behavior'))
            opto = intersect(observed, recording.intervals('optotagging'))
            if not len(behavior) or not len(opto) or len(intersect(behavior, opto)):
                raise ValueError(f'Expected nonempty, disjoint domains: {path.name}')
            combined = merge(np.vstack([behavior, opto]))
            for unit in selected.itertuples():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                    raise ValueError(f'Invalid spike times: {unit.global_unit_id}')
                stats = {name: interval_events(spikes, windows, threshold)[2]
                         for name, windows in [('behavior', behavior), ('opto', opto), ('combined', combined)]}
                # Verify the union excludes the gap and never invents cross-domain ISIs.
                for field in ['spikes', 'violations', 'duration_s']:
                    np.testing.assert_allclose(stats['combined'][field],
                                               stats['behavior'][field]+stats['opto'][field])
                evaluable = stats['behavior']['intervals'] > 0 and stats['combined']['intervals'] > 0
                row = dict(global_unit_id=unit.global_unit_id, recording_file=path.stem,
                           unit_id=unit.id, label=unit.label, region=unit.ccf_acronym,
                           sorting=unit.decoder_label, drift_ptp=unit.drift_ptp,
                           source_contamination_metric=metric,
                           source_contamination_value=getattr(unit, metric), evaluable=evaluable)
                for name, values in stats.items():
                    row.update({name+'_'+key: value for key, value in values.items()})
                rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty or frame.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty unique units')
    frame.to_csv(output/'unit_isi_ratio_comparison.csv', index=False)
    OmegaConf.save(OmegaConf.merge(cfg, {'unit_filters': filters}), output/'config.yaml')
    plot_comparison(frame, cutoff, output)
    valid = frame.loc[frame.evaluable]
    x, y = valid.behavior_isi_ratio, valid.combined_isi_ratio
    print(f'Selected {len(frame)}; evaluable {len(valid)}; insufficient ISIs {(~frame.evaluable).sum()}')
    print(f'Behavior below cutoff: {x.lt(cutoff).sum()}; crosses to at/above cutoff: '
          f'{(x.lt(cutoff)&y.ge(cutoff)).sum()}; both at/above: {(x.ge(cutoff)&y.ge(cutoff)).sum()}; '
          f'both below: {(x.lt(cutoff)&y.lt(cutoff)).sum()}; reverse: {(x.ge(cutoff)&y.lt(cutoff)).sum()}')
    print(f'Combined ratio higher: {y.gt(x).sum()}')
