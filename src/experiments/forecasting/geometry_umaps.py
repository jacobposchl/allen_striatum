"""Rebuild continuous and cue-centered views of the geometry-trained forecasting states."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.experiments.forecasting import dynamic_umap, pooled_cue_trial_umap
from src.experiments.forecasting.cue_reward_colors import run as reward_colors
from src.experiments.forecasting.pooled_rate_anatomy import run as rate_anatomy


def run_trials(cfg):
    root = Path(cfg.output) / 'cue_trial_latents'
    pooled_cfg = OmegaConf.merge(cfg, {'output': str(root / 'all_sessions')})
    pooled_cue_trial_umap.run(pooled_cfg)
    pooled_cue_trial_umap.plot_identity(pooled_cfg.output)
    rate_anatomy(pooled_cfg.output)
    source = Path(pooled_cfg.output)
    metadata = OmegaConf.load(source / 'config.yaml')
    coordinates = pd.read_csv(source / 'coordinates.csv', dtype={'animal': str})
    features = np.load(source / 'cache/dynamic_latents.npy')
    summary = pd.read_csv(source / 'session_summary.csv', dtype={'animal': str})
    import umap
    for record in summary.itertuples():
        ids = np.flatnonzero(coordinates.recording_id.eq(record.recording_id))
        table = coordinates.iloc[ids].copy()
        output = root / record.session[:10]
        output.mkdir(parents=True, exist_ok=False)
        mapped = umap.UMAP(n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist,
                           metric=cfg.umap.metric, random_state=cfg.seed, n_jobs=1).fit_transform(features[ids])
        table['umap_1'], table['umap_2'] = mapped.T
        table.to_csv(output / 'coordinates.csv', index=False)
        np.savez_compressed(output / 'trial_features.npz', dynamic=features[ids])
        session_cfg = OmegaConf.merge(cfg, dict(
            output=str(output), recording=record.recording_id,
            source_identity=metadata.sources[record.recording_id].source_identity,
            checkpoint_sha256=metadata.checkpoint_sha256,
            feature_definition=metadata.feature_definition,
            scope='Fresh session-specific UMAP on exact cue-centered pre/post population states.'))
        OmegaConf.save(session_cfg, output / 'config.yaml')
        pooled_cue_trial_umap.plot_maps(table, summary.loc[summary.recording_id.eq(record.recording_id)], output, cfg.seed, cfg.get('title_prefix'))
        reward_colors(output)
        print(f'Saved {record.session[:10]} trial UMAP and reward-history/probability colors', flush=True)


def run_continuous(cfg):
    saved = torch.load(cfg.checkpoint, map_location='cpu', weights_only=False)
    for key in saved['recordings']:
        date = key.split('_')[1]
        session_cfg = OmegaConf.merge(cfg, dict(recording=key, output=str(Path(cfg.output) / 'dynamic_umap' / date)))
        dynamic_umap.run(session_cfg)
        dynamic_umap.refine_maps(session_cfg.output)
