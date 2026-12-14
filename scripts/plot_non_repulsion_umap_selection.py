"""Render selected metadata colorings using the existing non-repulsion UMAPs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.experiments.reconstruction.latent_map_plots import (
    STATIC_COLORS, TRIAL_COLORS, PAIR_COLORS, plot_maps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs/latent_maps')
    args = parser.parse_args()
    source = Path(args.source)
    output = source / 'selected_umaps'
    output.mkdir(exist_ok=True)
    cfg = OmegaConf.load(source / 'config.yaml')
    frames = {name: pd.read_csv(source / f'{name}_coordinates.csv') for name in ('static', 'trial', 'joint')}
    duration = frames['trial'].set_index('stored_trial_index').bout_duration_s
    if not duration.index.is_unique:
        raise ValueError('Trial identifiers must be unique for duration mapping.')
    frames['joint']['bout_duration_s'] = frames['joint'].stored_trial_index.map(duration)
    if frames['joint'].bout_duration_s.isna().any():
        raise ValueError('Missing lick-bout duration for a joint point.')
    specs = {
        'static': STATIC_COLORS[:3],
        'trial': [spec for spec in TRIAL_COLORS if spec[0] in ('choice', 'outcome', 'condition', 'bout_duration_s')],
        'joint': [('firing_rate_hz', 'Mean response firing rate (Hz)', 'rate')]
                 + [spec for spec in PAIR_COLORS if spec[0] not in ('firing_rate_hz', 'split')]
                 + [('bout_duration_s', 'Lick-bout duration (s)', 'continuous')],
    }
    titles = {'static': 'Static latent · 1 dot = 1 neuron',
              'trial': 'Trial latent · 1 dot = 1 trial',
              'joint': 'Combined neural trial representation · 1 dot = one neuron in one trial'}
    for name, frame in frames.items():
        plot_maps(frame, name, titles[name], None, None, output, cfg,
                  specs=specs[name], methods=('umap',), outline_validation=False,
                  figure_title=titles[name])
        print(f'Saved {name}: {len(frame):,} points; {len(specs[name])} panels', flush=True)
    model_source = Path(cfg.source)
    recordings = pd.read_csv(model_source / 'recordings.csv')
    if len(recordings) != 1:
        raise ValueError('Joint CCF maps require a single recording.')
    units = pd.read_csv(model_source / 'recordings' / str(recordings.session.iloc[0]) / 'units.csv')
    ccf_fields = ['ccf_dv', 'ccf_ml', 'ccf_ap']
    anatomy = units[['id', *ccf_fields]].rename(columns={'id': 'unit_id'})
    joint_ccf = frames['joint'].merge(anatomy, on='unit_id', how='left', validate='many_to_one', sort=False)
    if not np.isfinite(joint_ccf[ccf_fields]).all().all():
        raise ValueError('Missing or nonfinite CCF coordinates for joint UMAP points.')
    np.testing.assert_array_equal(joint_ccf[['umap_1', 'umap_2']], frames['joint'][['umap_1', 'umap_2']])
    ccf_specs = [(field, f'CCF {label} (µm)', 'continuous') for field, label in zip(
        ccf_fields, ['dorsal–ventral', 'medial–lateral', 'anterior–posterior'])]
    ccf_title = 'Combined neural trial representation · CCF position'
    plot_maps(joint_ccf, 'joint_ccf', ccf_title, None, None, output, cfg,
              specs=ccf_specs, methods=('umap',), outline_validation=False,
              figure_title=ccf_title + f'\n{joint_ccf.unit_id.nunique()} neurons · {len(joint_ccf):,} neuron–trial points · Original UMAP coordinates')
    print(f'Saved joint CCF: {len(joint_ccf):,} points; 3 panels', flush=True)
    sections = ''.join(f'<h2>{titles[name]}</h2><a href="{name}_umap.png"><img src="{name}_umap.png" alt="{titles[name]}"></a>' for name in frames)
    sections += f'<h2>{ccf_title}</h2><a href="joint_ccf_umap.png"><img src="joint_ccf_umap.png" alt="{ccf_title}"></a>'
    (output / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>December 10 · Non-repulsion UMAPs</title><style>body{font:16px system-ui;max-width:1900px;margin:24px auto;padding:0 20px}img{width:100%}h2{font-size:20px}</style>'
        '<h1>December 10 · Non-repulsion model</h1>' + sections + '</html>')
    print((output / 'index.html').resolve())
