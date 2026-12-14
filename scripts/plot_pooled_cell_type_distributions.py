"""Regenerate firing-rate and waveform distributions, pooling CP and ACB by D1/D2."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning import cell_type_firing_distributions as firing
from src.experiments.tuning import cell_type_waveform_distributions as waveform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/experiments/pooled_cell_type_distributions')
    args = parser.parse_args()
    require_compute()
    output = resolve(args.output)
    filters = load_unit_filters()
    firing_cfg = OmegaConf.load(resolve('src/configs/cell_type_firing_distributions.yaml'))
    waveform_cfg = OmegaConf.load(resolve('src/configs/cell_type_waveform_distributions.yaml'))
    for cfg in [firing_cfg, waveform_cfg]:
        cfg.labels = ['D1', 'D2']
        cfg.unit_filters = filters
        cfg.output = str(output)
    if (firing_cfg.recording_root != waveform_cfg.recording_root
            or list(firing_cfg.regions) != list(waveform_cfg.regions)):
        raise ValueError('Both figures must use the same recordings and anatomical selection')

    waveform_data, waveform_support = waveform.collect_units(waveform_cfg)
    rows, support = [], []
    for path in sorted(resolve(firing_cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            local, session, _ = firing.extract_session(recording, firing_cfg)
        rows.extend(local)
        if session is not None:
            support.append(session)
        print(f'{path.stem}: {len(local)} tagged units', flush=True)
    firing_data = pd.DataFrame(rows)
    if (firing_data.empty or firing_data.global_unit_id.duplicated().any()
            or set(firing_data.global_unit_id) != set(waveform_data.global_unit_id)):
        raise ValueError('The figures must contain identical, nonduplicated unit samples')
    metrics = ['session_mean_hz', 'ipsi_minus_contra_hz',
               'reward_minus_omission_hz', 'trial_minus_nontrial_hz']
    if not np.isfinite(firing_data[metrics].to_numpy(float)).all():
        raise ValueError('Each selected unit must have all four firing-rate measures')
    firing_support = pd.DataFrame(support)
    identities = waveform_support.set_index('recording').source_identity
    if not firing_support.source_identity.eq(firing_support.recording.map(identities)).all():
        raise ValueError('Source recordings changed between feature extraction passes')

    colors = {'D1': '#d17b31', 'D2': '#347eb8'}
    for data in [firing_data, waveform_data]:
        data['group'] = data.label
    waveform_cfg.group_colors = colors
    output.mkdir(parents=True, exist_ok=True)
    firing.draw_distributions(firing_data, None, output/'d1_d2_firing_distributions.png',
                              group_colors=colors, rate_only=True)
    waveform.draw_distributions(waveform_data, waveform_cfg,
                                output/'d1_d2_waveform_distributions.png')
    firing_data.to_csv(output/'unit_firing_metrics.csv', index=False)
    waveform_data.to_csv(output/'unit_waveform_features.csv', index=False)
    firing_support.to_csv(output/'session_support.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(group_by='label', group_colors=colors,
                                        firing_rate_panels=metrics,
                                        firing=firing_cfg, waveform=waveform_cfg)),
                   output/'config.yaml')
    print(firing_data.groupby('label').size().to_string())
    print(f'Saved both figures to {output}')


if __name__ == '__main__':
    main()
