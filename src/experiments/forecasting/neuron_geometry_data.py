"""Extract per-neuron embeddings with population attention isolated between neuron halves."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import selected_units
from src.models.population_forecast import PopulationForecastNuCLR
from src.experiments.forecasting.cue_trial import cue_counts


@torch.inference_mode()
def extract(model, windows, indices, cfg):
    states, embeddings = [], []
    for start in range(0, len(windows), cfg.batch_size):
        batch = torch.as_tensor(windows[start:start + cfg.batch_size, indices],
                                dtype=torch.float32, device=cfg.device)
        result = model(batch)
        states.append(result.population_state.cpu().numpy())
        embeddings.append(result.embedding.cpu().numpy())
    return np.concatenate(states), np.concatenate(embeddings)


def prepare(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    saved = OmegaConf.load(source / 'config.yaml')
    checkpoint_hash = sha256(Path(saved.checkpoint))
    if checkpoint_hash != saved.checkpoint_sha256:
        raise ValueError('Checkpoint changed since trial extraction')
    provenance = dict(checkpoint_sha256=checkpoint_hash, source_identity=saved.source_identity,
                      source_coordinates_sha256=sha256(source / 'coordinates.csv'), seed=int(cfg.seed),
                      feature='pooled embedding before projector; [-1,0) and [0,1) s; isolated subset attention')
    if (cache / 'extraction.yaml').exists():
        if OmegaConf.to_container(OmegaConf.load(cache / 'extraction.yaml')) != provenance:
            raise ValueError('Cached extraction configuration differs')
        table = pd.read_csv(output / 'trials.csv')
        units = pd.read_csv(output / 'units.csv')
        if all((cache / f'{model}_{subset}.npz').exists()
               for model in ['trained', 'untrained'] for subset in ['full', 'half_0', 'half_1']):
            print('Using verified cached neuron embeddings', flush=True)
            return table, units, saved
    checkpoint = torch.load(saved.checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(checkpoint['config'])
    if training.model.time_bins * training.bin_size_s != 1:
        raise ValueError('Expected one-second model contexts')
    table = pd.read_csv(source / 'coordinates.csv')
    with Recording(saved.recording) as recording:
        _, units = selected_units(recording, training.regions, training.sorting)
        expected = checkpoint['recordings'][saved.recording_id]
        if recording.identity != saved.source_identity or units.source_unit_row.to_list() != expected['source_unit_rows']:
            raise ValueError('Recording or unit identities changed')
        counts = cue_counts(recording, units, table.goCue_start_time.to_numpy(),
                            training.model.time_bins, training.bin_size_s)
    units = units.reset_index(drop=True)
    units['neuron_half'] = -1
    rng = np.random.default_rng(cfg.seed)
    for _, group in units.groupby(['ccf_acronym', 'decoder_label'], sort=True):
        ids = rng.permutation(group.index.to_numpy())
        units.loc[ids, 'neuron_half'] = np.arange(len(ids)) % 2
    windows = counts.reshape(len(table), len(units), 2, 50).transpose(0, 2, 1, 3).reshape(-1, len(units), 50)
    # Rates are per-unit context counts / 1 s; paired phases remain separate.
    rates = counts.reshape(len(table), len(units), 2, 50).sum(-1).transpose(0, 2, 1)
    speed_table = pd.read_csv(source / 'running_geometry/trial_coordinates.csv')
    if not np.array_equal(speed_table.stored_trial_index, table.stored_trial_index):
        raise ValueError('Speed rows are not aligned with trial features')
    np.savez_compressed(cache / 'behavior_controls.npz', rates=rates,
                        speed=speed_table[['pre_speed_cm_s', 'post_speed_cm_s']].to_numpy())
    torch.set_num_threads(cfg.cpu_threads)
    for name in ['trained', 'untrained']:
        torch.manual_seed(training.seed)
        model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
        if name == 'trained':
            model.load_state_dict(checkpoint['model'], strict=True)
        for subset, indices in [('full', np.arange(len(units))),
                                ('half_0', np.flatnonzero(units.neuron_half.eq(0))),
                                ('half_1', np.flatnonzero(units.neuron_half.eq(1)))]:
            print(f'Extracting {name} {subset}: {len(table)} trials, {len(indices)} units', flush=True)
            state, embedding = extract(model, windows, indices, cfg)
            state = state.reshape(len(table), 2, -1)
            embedding = embedding.reshape(len(table), 2, len(indices), -1)
            if subset == 'full':
                with np.load(source / 'trial_features.npz') as existing:
                    target = existing['dynamic' if name == 'trained' else 'untrained_dynamic']
                    np.testing.assert_allclose(state.reshape(len(table), -1), target, atol=2e-5, rtol=2e-5)
            if not np.isfinite(embedding).all() or np.any(np.linalg.norm(embedding, axis=-1) == 0):
                raise ValueError('Invalid neuron embeddings')
            np.savez_compressed(cache / f'{name}_{subset}.npz', dynamic=state, embedding=embedding, unit_indices=indices)
        del model
    table.to_csv(output / 'trials.csv', index=False)
    units.to_csv(output / 'units.csv', index=False)
    OmegaConf.save(OmegaConf.create(provenance), cache / 'extraction.yaml')
    return table, units, saved
