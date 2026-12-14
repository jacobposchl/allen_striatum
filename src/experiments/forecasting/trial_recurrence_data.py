"""Exact cue windows and complementary neuron subsets for recurrence analysis."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import selected_units
from src.models.population_forecast import PopulationForecastNuCLR
from src.experiments.forecasting.cue_running_geometry import window_speed


@torch.inference_mode()
def encode(model, counts, unit_indices, cfg):
    states = []
    for start in range(0, len(counts), cfg.batch_size):
        batch = torch.as_tensor(counts[start:start + cfg.batch_size, unit_indices],
                                dtype=torch.float32, device=cfg.device)
        states.append(model(batch).population_state.cpu().numpy())
    return np.concatenate(states)


def prepare(cfg, output):
    source = Path(cfg.source)
    saved = OmegaConf.load(source / 'config.yaml')
    if sha256(Path(saved.checkpoint)) != saved.checkpoint_sha256:
        raise ValueError('Checkpoint changed')
    checkpoint = torch.load(saved.checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(checkpoint['config'])
    table = pd.read_csv(source / 'coordinates.csv')
    offsets = np.asarray(cfg.context_end_offsets_s, float)
    if not np.array_equal(offsets, [0, 1, 2, 3]):
        raise ValueError('This analysis uses four one-second windows spanning cue -1 to +3 s')
    run = Path(saved.checkpoint).parent
    intervals = pd.read_csv(run / 'recordings' / saved.recording_id / 'partitions.csv')
    table['analysis_partition'], table['analysis_block'] = 'boundary', -1
    for interval in intervals.itertuples():
        valid = (table.goCue_start_time - 1 >= interval.start_s) & (table.goCue_start_time + 3 <= interval.stop_s)
        table.loc[valid, ['analysis_partition', 'analysis_block']] = [interval.partition, interval.block]
    cues = table.goCue_start_time.to_numpy()
    with Recording(saved.recording) as recording:
        _, units = selected_units(recording, training.regions, training.sorting)
        expected = checkpoint['recordings'][saved.recording_id]
        if recording.identity != saved.source_identity or units.source_unit_row.to_list() != expected['source_unit_rows']:
            raise ValueError('Recording or selected unit identities differ')
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        if np.any(cues - 1 < bounds[0, 0]) or np.any(cues + 3 > bounds[-1, 1]):
            raise ValueError('Full trial trajectory extends outside behavior')
        bin_s = float(training.bin_size_s)
        edges = origin + cues[:, None] + np.arange(-50, 151)[None] * bin_s
        fine = np.empty((len(table), len(units), 200), dtype=np.uint16)
        coarse_edges = origin + cues[:, None] + np.linspace(-1, 3, 17)[None]
        coarse = np.empty((len(table), len(units), 16), dtype=np.uint16)
        print(f'Binning {len(table)} trials × {len(units)} units from original spikes', flush=True)
        for j, unit in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(unit))
            a = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1)
            b = np.diff(np.searchsorted(spikes, coarse_edges, side='left'), axis=1)
            if max(a.max(), b.max()) > np.iinfo(np.uint16).max:
                raise ValueError('Spike count overflow')
            fine[:, j], coarse[:, j] = a, b
        speed_time, speed_values = recording.signal('speed', domain='behavior')
        speed_time -= origin
        speed = np.column_stack([window_speed(speed_time, speed_values, cues + offset - 1,
                                             cues + offset, .95)[0] for offset in offsets])
    if not np.isfinite(speed).all():
        raise ValueError('Missing speed coverage in trial windows')
    # Balance regions and sorting quality; both halves include silent units.
    rng = np.random.default_rng(cfg.seed)
    units = units.reset_index(drop=True)
    units['neuron_half'] = -1
    for _, group in units.groupby(['ccf_acronym', 'decoder_label'], sort=True):
        ids = rng.permutation(group.index.to_numpy())
        units.loc[ids, 'neuron_half'] = np.arange(len(ids)) % 2
    counts = fine.reshape(len(table), len(units), 4, 50).transpose(0, 2, 1, 3).reshape(-1, len(units), 50)
    torch.set_num_threads(cfg.cpu_threads)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    features = {}
    for name, ids in [('full', np.arange(len(units))),
                      ('half_0', np.flatnonzero(units.neuron_half.eq(0))),
                      ('half_1', np.flatnonzero(units.neuron_half.eq(1)))]:
        print(f'Encoding {name}: {len(ids)} input units, {len(counts)} windows', flush=True)
        features[name] = encode(model, counts, ids, cfg).reshape(len(table), 4, -1)
    with np.load(source / 'trial_features.npz') as old:
        # First two exact windows must reproduce the already-reviewed 64D trial representation.
        np.testing.assert_allclose(features['full'][:, :2].reshape(len(table), -1), old['dynamic'], atol=2e-5, rtol=2e-5)
    del model
    torch.manual_seed(training.seed)
    model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
    print('Encoding untrained control with the same four contexts', flush=True)
    features['untrained'] = encode(model, counts, np.arange(len(units)), cfg).reshape(len(table), 4, -1)
    del model
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    np.savez_compressed(output / 'cache/trial_data.npz', **features, spike_counts_250ms=coarse,
                        context_population_counts=fine.reshape(len(table), len(units), 4, 50).sum(-1), speed_cm_s=speed)
    table.to_csv(output / 'trials.csv', index=False)
    units.to_csv(output / 'units.csv', index=False)
    return table, units, features, coarse, fine.reshape(len(table), len(units), 4, 50).sum(-1), speed, saved
