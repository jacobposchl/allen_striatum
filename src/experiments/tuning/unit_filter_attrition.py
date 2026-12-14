"""Sequential filtering and leave-one-filter-out recovery across CP/ACB units."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def qc_components(units, qc_field='default_qc'):
    """Resolve the previously audited source rules, requiring an exact flag match."""
    presence = pd.to_numeric(units.presence_ratio, errors='coerce').gt(.8)
    amplitude = pd.to_numeric(units.amplitude_cutoff, errors='coerce').lt(.1)
    candidates = []
    # Source processing records use ISI in nine sessions and RP in two.
    # Match against every source unit, not just the labeled subset being plotted.
    metrics = (['isi_violations_ratio_behavior'] if qc_field == 'default_qc_behavior'
               else ['isi_violations_ratio', 'rp_contamination'])
    for metric in metrics:
        contamination = pd.to_numeric(units[metric], errors='coerce').lt(.5)
        reconstructed = contamination & presence & amplitude
        if reconstructed.eq(units[qc_field]).fillna(False).all():
            candidates.append((metric, contamination))
    if len(candidates) != 1:
        raise ValueError('Source default-QC rule is ambiguous or not reproduced exactly')
    metric, contamination = candidates[0]
    return metric, {'contamination': ~contamination, 'presence_ratio': ~presence,
                    'amplitude_cutoff': ~amplitude}


def draw_filter_panels(counts, output):
    colors = {'Tagged': '#d34b51', 'Untagged': '#a6adb7'}
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False})
    fig = plt.figure(figsize=(13, 10), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[.42, 1.58], height_ratios=[6, 5])
    for row, panel in enumerate(['sequential', 'recovery']):
        frame = counts.loc[counts.panel.eq(panel)].sort_values('order')
        labels = fig.add_subplot(grid[row, 0])
        ax = fig.add_subplot(grid[row, 1])
        y = np.arange(len(frame))
        upper = len(frame)-.4
        labels.set(xlim=(0, 1), ylim=(upper, -.7))
        labels.axis('off')
        for i, record in enumerate(frame.itertuples()):
            display = 'drift_ptp' if record.criterion == 'drift_ptp' else record.display
            labels.text(.98, i, display, ha='right', va='center', fontsize=12)
        if panel == 'sequential':
            qc_rows = np.flatnonzero(frame.criterion.isin(['contamination', 'presence_ratio', 'amplitude_cutoff']))
            if len(qc_rows):
                lo, hi = qc_rows.min()-.3, qc_rows.max()+.3
                labels.plot([.44, .40, .40, .44], [lo, lo, hi, hi], color='#555555', lw=1.3)
                labels.text(.32, (lo+hi)/2, 'Default QC', rotation=90,
                            ha='center', va='center', weight='bold', fontsize=11)
        ax.barh(y, frame.tagged, height=.56, color=colors['Tagged'])
        ax.barh(y, frame.untagged, left=frame.tagged, height=.56, color=colors['Untagged'])
        maximum = max(int(frame.total.max()), 1)
        for i, record in enumerate(frame.itertuples()):
            values = HPacker(children=[
                TextArea(f'{record.tagged:,}', textprops=dict(color=colors['Tagged'], fontsize=13.75)),
                TextArea(f'{record.untagged:,}', textprops=dict(color='#7d8590', fontsize=13.75))],
                align='center', pad=0, sep=9)
            ax.add_artist(AnnotationBbox(values, (record.total, i), xybox=(7, 0),
                                        xycoords='data', boxcoords='offset points',
                                        box_alignment=(0, .5), frameon=False))
        title = ('A   Units after each filtering step' if panel == 'sequential' else
                 'B   Units recovered by dropping the filter')
        ax.set_title(title, loc='left', fontsize=16, weight='bold', pad=18)
        ax.set(xlim=(0, 4500 if panel == 'sequential' else maximum*1.25),
               ylim=(upper, -.7), yticks=[],
               xlabel='total units' if panel == 'sequential' else 'units recovered')
        if panel == 'sequential':
            ax.set_xticks(np.arange(0, 4501, 500))
        ax.grid(axis='x', alpha=.14)
        ax.set_axisbelow(True)
    fig.legend(handles=[Patch(color=colors['Tagged'], label='Tagged (D1 or D2)'),
                        Patch(color=colors['Untagged'], label='Untagged')],
               loc='outside upper right', frameon=False, ncol=2, fontsize=11)
    fig.savefig(output/'unit_filter_attrition.png', dpi=180)
    plt.close(fig)


def run(cfg):
    filters = load_unit_filters(cfg.get('unit_filters'))
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    parts, rules = [], []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            units = recording.units.copy()
            metric, failures = qc_components(units, filters.qc_field)
            units['recording_file'] = path.stem
            units['contamination_metric'] = metric
            units['contamination_value'] = units[metric]
            for name, failed in failures.items():
                units['excluded_'+name] = failed
            units['excluded_sorting'] = ~unit_filter_mask(units, dict(
                regions=None, sorting=list(filters.sorting),
                require_default_qc=False, require_drift_ptp=False))
            units['excluded_drift_ptp'] = pd.to_numeric(units.drift_ptp, errors='coerce').isna()
            units['passes_all_filters'] = unit_filter_mask(units, filters)
            parts.append(units)
            rules.append(dict(recording=path.stem, contamination_metric=metric,
                              contamination_max_exclusive=.5, presence_min_exclusive=.8,
                              amplitude_max_exclusive=.1, verified_source_units=len(units)))
    source = pd.concat(parts, ignore_index=True)
    units = source.loc[source.ccf_acronym.isin(cfg.regions)].copy()
    if units.empty or units.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty unique units')
    if not units.label.isin(list(cfg.tagged_labels)+['Unlabeled']).all():
        raise ValueError('Unexpected cell labels need an explicit tagging-group assignment')
    units['tagged'] = units.label.isin(cfg.tagged_labels)
    criteria = [('sorting', 'Keep SUA + MUA', 'Sorting label')]
    if filters.require_default_qc:
        criteria += [('contamination', 'Contamination', 'Contamination'),
                     ('presence_ratio', 'Presence ratio', 'Presence ratio'),
                     ('amplitude_cutoff', 'Amplitude cutoff', 'Amplitude cutoff')]
    if filters.require_drift_ptp:
        criteria.append(('drift_ptp', 'Require drift metric', 'Drift metric availability'))
    columns = ['excluded_'+name for name, _, _ in criteria]
    failures = units[columns].to_numpy(bool)
    final = ~failures.any(axis=1)
    tagged = units.tagged.to_numpy()
    np.testing.assert_array_equal(final, units.passes_all_filters)
    records, session_records = [], []
    masks = [('sequential', 'raw', 'Raw sample', np.ones(len(units), bool))]
    keep = np.ones(len(units), bool)
    for j, (name, display, _) in enumerate(criteria):
        keep = keep & ~failures[:, j]
        masks.append(('sequential', name, display, keep.copy()))
    recovery_masks = []
    for j, (name, _, display) in enumerate(criteria):
        remaining = np.delete(failures, j, axis=1)
        relaxed = ~remaining.any(axis=1)
        recovered = relaxed & ~final
        # Recovery is exactly the set failing only the dropped component.
        np.testing.assert_array_equal(recovered, failures[:, j] & (failures.sum(axis=1) == 1))
        if int(relaxed.sum()) != int(final.sum()+recovered.sum()):
            raise ValueError('Recovery does not reconcile with the final sample')
        units['recovered_without_'+name] = recovered
        recovery_masks.append(('recovery', name, display, recovered))
    recovery_masks.sort(key=lambda item: int(item[3].sum()), reverse=True)
    masks.extend(recovery_masks)
    order = {'sequential': 0, 'recovery': 0}
    for panel, name, display, mask in masks:
        values = dict(panel=panel, criterion=name, order=order[panel], display=display)
        records.append(dict(values, total=int(mask.sum()), tagged=int((mask&tagged).sum()),
                            untagged=int((mask&~tagged).sum())))
        for recording in units.recording_file.unique():
            local = mask & units.recording_file.eq(recording).to_numpy()
            session_records.append(dict(values, recording=recording, total=int(local.sum()),
                                        tagged=int((local&tagged).sum()), untagged=int((local&~tagged).sum())))
        order[panel] += 1
    counts = pd.DataFrame(records)
    counts.to_csv(output/'filter_counts.csv', index=False)
    pd.DataFrame(session_records).to_csv(output/'filter_counts_by_session.csv', index=False)
    pd.DataFrame(rules).to_csv(output/'source_qc_rules.csv', index=False)
    fields = ['global_unit_id', 'recording_file', 'ccf_acronym', 'label', 'tagged', 'decoder_label',
              'default_qc', 'drift_ptp', 'contamination_metric', 'contamination_value',
              'presence_ratio', 'amplitude_cutoff', 'passes_all_filters'] + columns
    fields += ['recovered_without_'+name for name, _, _ in criteria]
    if filters.qc_field not in fields:
        fields.append(filters.qc_field)
    units[fields].to_csv(output/'unit_filter_audit.csv', index=False)
    OmegaConf.save(OmegaConf.merge(cfg, {'unit_filters': filters}), output/'config.yaml')
    draw_filter_panels(counts, output)
    print(counts[['panel', 'criterion', 'total', 'tagged', 'untagged']].to_string(index=False))
    print('Verified source QC flags, shared eligibility, and each leave-one-filter-out recovery.')
