"""Persist behavior-domain QC and compare eligibility with unchanged other filters."""
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from preprocess.allen_striatum_active.behavior_quality import compute_behavior_quality, write_behavior_quality
from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def plot_recovery(counts, output):
    data = counts.loc[counts.scope.eq('All recorded regions')].set_index('category').loc[
        ['Original QC', 'Behavior QC']]
    fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
    x = np.arange(len(data))
    ax.bar(x, data.tagged, color='#d34b51', width=.55, label='Tagged (D1 or D2)')
    ax.bar(x, data.untagged, bottom=data.tagged, color='#a6adb7', width=.55, label='Untagged')
    for position, row in zip(x, data.itertuples()):
        ax.text(position, row.tagged/2, f'{row.tagged:,}', ha='center', va='center',
                color='white', fontsize=14, weight='bold')
        ax.text(position, row.tagged+row.untagged/2, f'{row.untagged:,}',
                ha='center', va='center', color='#20252b', fontsize=14, weight='bold')
        ax.annotate(f'{row.total:,}', (position, row.total), xytext=(0, 8),
                    textcoords='offset points', ha='center', fontsize=14)
    ax.set(xticks=x, xticklabels=['Original QC', 'Behavioral QC'], ylabel='Units',
           ylim=(0, max(data.total.max()*1.1, 1)), xlim=(-.65, 1.65))
    ax.tick_params(axis='both', labelsize=12)
    ax.set_title('Unit recovery with behavior-domain QC', loc='left', fontsize=17, pad=45)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.01), ncol=2, frameon=False, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', alpha=.16)
    ax.set_axisbelow(True)
    fig.savefig(output/'behavior_qc_unit_recovery.png', dpi=200)
    plt.close(fig)


def run(cfg):
    filters = load_unit_filters(cfg.unit_filters)
    if not filters.require_default_qc:
        raise ValueError('QC must be enabled to compare the two definitions')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    staged, frames = [], []
    parameters = {key: float(cfg[key]) for key in
                  ['isi_threshold_s', 'ratio_cutoff', 'presence_cutoff', 'amplitude_cutoff']}
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            values = compute_behavior_quality(recording.file, **parameters)
            units = recording.units.copy()
            old_qc = units.default_qc.copy()
            old_keep = unit_filter_mask(units, OmegaConf.merge(filters, {'qc_field': 'default_qc'}))
            new_keep = unit_filter_mask(units.assign(default_qc_behavior=values['default_qc_behavior']),
                                        OmegaConf.merge(filters, {'qc_field': 'default_qc_behavior'}))
            # Save identities and original flags before any writes.
            staged.append((path, values, units.global_unit_id.to_numpy(), old_qc.to_numpy()))
            frame = units[['global_unit_id', 'ccf_acronym', 'label', 'decoder_label',
                           'default_qc', 'drift_ptp', 'presence_ratio', 'amplitude_cutoff']].copy()
            frame['recording_file'] = path.stem
            for field in ['isi_violations_ratio_behavior', 'default_qc_behavior']:
                frame[field] = values[field]
            for field in ['spike_count', 'interval_count', 'violations']:
                frame['behavior_'+field] = values[field]
            frame['behavior_duration_s'] = values['metadata']['duration_s']
            frame['original_eligible'] = old_keep
            frame['behavior_eligible'] = new_keep
            frame['recovered'] = new_keep & ~old_keep
            frame['lost'] = old_keep & ~new_keep
            frames.append(frame)
            print(f'Computed {path.stem[:23]}: {len(units)} units', flush=True)
    if not frames:
        raise ValueError('No recordings found')
    all_units = pd.concat(frames, ignore_index=True)
    if all_units.global_unit_id.duplicated().any():
        raise ValueError('Duplicate unit identities')
    # Refuse conflicts before modifying any recording.
    for path, values, _, _ in staged:
        with h5py.File(path, 'r') as file:
            for name in ['isi_violations_ratio_behavior', 'default_qc_behavior']:
                if name in file['quality']:
                    existing = file['quality'][name]
                    if not np.array_equal(existing[:], values[name], equal_nan=True) or any(
                            existing.attrs.get(k) != v for k, v in values['metadata'].items()):
                        raise ValueError(f'Conflicting annotation: {path.name}/{name}')
    for path, values, identities, old_qc in staged:
        with h5py.File(path, 'r+') as file:
            write_behavior_quality(file, values)
        with Recording(path) as recording:
            units = recording.units
            np.testing.assert_array_equal(units.global_unit_id, identities)
            np.testing.assert_array_equal(units.default_qc.to_numpy(), old_qc)
            for name in ['isi_violations_ratio_behavior', 'default_qc_behavior']:
                np.testing.assert_equal(units[name].to_numpy(), values[name])
        print(f'Annotated and verified {path.stem[:23]}', flush=True)
    categories = [('Original QC', 'original_eligible'), ('Behavior QC', 'behavior_eligible'),
                  ('Newly recovered', 'recovered'), ('Newly excluded', 'lost')]
    counts = []
    for scope, selected in [('All recorded regions', all_units),
                            ('CP + ACB', all_units.loc[all_units.ccf_acronym.isin(['CP', 'ACB'])])]:
        tagged = selected.label.isin(['D1', 'D2'])
        for category, field in categories:
            eligible = selected[field]
            counts.append(dict(scope=scope, category=category, total=int(eligible.sum()),
                               tagged=int((eligible & tagged).sum()), untagged=int((eligible & ~tagged).sum())))
        assert selected.behavior_eligible.sum() == selected.original_eligible.sum()+selected.recovered.sum()-selected.lost.sum()
    counts = pd.DataFrame(counts)
    counts.to_csv(output/'recovery_counts.csv', index=False)
    all_units.to_csv(output/'unit_behavior_quality.csv', index=False)
    OmegaConf.save(OmegaConf.merge(cfg, {'unit_filters': filters}), output/'config.yaml')
    plot_recovery(counts, output)
    print(counts.to_string(index=False))
    print(f'Annotated {len(all_units)} units in {len(staged)} files; '
          f'{all_units.isi_violations_ratio_behavior.isna().sum()} ratios unavailable.')
