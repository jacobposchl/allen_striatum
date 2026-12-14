"""Fixed pretrained session identities and exact cue-aligned reconstruction samples."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units, spike_counts
from src.experiments.forecasting.cue_trial import cue_counts
from src.models.population_forecast import PopulationForecastNuCLR


@torch.inference_mode()
def session_embedding(model, counts, ends, batch_size, device):
    """Uniform window mean of trained NuCLR embeddings, then L2 normalization."""
    total = torch.zeros(counts.shape[0], model.dim, dtype=torch.float64, device=device)
    for start in range(0, len(ends), batch_size):
        windows = np.stack([counts[:, end - model.time_bins:end] for end in ends[start:start + batch_size]])
        value = model(torch.as_tensor(windows, dtype=torch.float32, device=device)).embedding
        total += value.double().sum(0)
    mean = (total / len(ends)).float()
    if not torch.isfinite(mean).all() or torch.any(mean.norm(dim=-1) < 1e-8):
        raise ValueError('Invalid session-averaged identity vectors')
    return F.normalize(mean, dim=-1).cpu()


def prepare(cfg, output):
    checkpoint = torch.load(cfg.identity_checkpoint, map_location='cpu', weights_only=False)
    old = OmegaConf.create(checkpoint['config'])
    if cfg.bin_size_s != old.bin_size_s or cfg.model.dim != old.model.dim:
        raise ValueError('Reconstruction and source identity dimensions/bin sizes must agree')
    inventory = pd.read_csv(Path(cfg.identity_checkpoint).parent / 'recordings.csv')
    inventory = inventory.loc[inventory.recording_id.isin(checkpoint['recordings'])].copy()
    if set(inventory.recording_id) != set(checkpoint['recordings']):
        raise ValueError('Missing source recording metadata')
    model = PopulationForecastNuCLR(**OmegaConf.to_container(old.model)).to(cfg.device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    records, tables, rows = {}, [], []
    half = round(cfg.seconds_each_side / cfg.bin_size_s)
    stride = round(cfg.identity_stride_s / cfg.bin_size_s)
    if stride < 1 or not np.isclose(stride * cfg.bin_size_s, cfg.identity_stride_s):
        raise ValueError('Identity stride must be an integer number of bins')
    if not np.isclose(half * cfg.bin_size_s, cfg.seconds_each_side) or 2 * half != cfg.model.time_bins:
        raise ValueError('Cue window must exactly match model time bins')
    for entry in inventory.itertuples():
        key = entry.recording_id
        expected = checkpoint['recordings'][key]
        directory = output / 'recordings' / key
        directory.mkdir(parents=True)
        with Recording(entry.path) as recording:
            origin = float(recording.info['origin_s'])
            _, units = selected_units(recording, old.regions, old.sorting)
            if recording.identity != expected['source_identity'] or units.source_unit_row.to_list() != expected['source_unit_rows']:
                raise ValueError(f'Identity source changed: {key}')
            trials, info = audit_trials(recording)
            bounds = recording.intervals('behavior') - origin
            bounds[:, 1] = np.minimum(bounds[:, 1], info['opto_start_s'] - 3)
            if np.any(bounds[:, 1] <= bounds[:, 0]):
                raise ValueError('Invalid behavioral domain')
            averages, window_counts = [], []
            for low, high in bounds:
                edges = np.arange(low, high + cfg.bin_size_s * .001, cfg.bin_size_s)
                counts = spike_counts(recording, units, edges)
                ends = np.arange(model.time_bins, counts.shape[1] + 1, stride)
                if not len(ends):
                    continue
                print(f'Identity averaging: {key}, {len(units)} units × {len(ends)} one-second windows', flush=True)
                averages.append(session_embedding(model, counts, ends, cfg.identity_batch_size, cfg.device))
                window_counts.append(len(ends))
            # Current cohort has a single behavior interval: avoid renormalizing interval means.
            if len(averages) != 1:
                raise ValueError('Expected one contiguous behavioral domain for session averaging')
            identities = averages[0]
            table = trials.loc[trials.usable & trials.animal_response.isin([0, 1]) & trials.rewarded.isin([0, 1])].copy()
            table['window_start_s'] = table.goCue_start_time - cfg.seconds_each_side
            table['window_stop_s'] = table.goCue_start_time + cfg.seconds_each_side
            inside = np.zeros(len(table), bool)
            for low, high in bounds:
                inside |= table.window_start_s.ge(low) & table.window_stop_s.le(high)
            table = table.loc[inside].sort_values('goCue_start_time').reset_index(drop=True)
            if len(table) < 3:
                raise ValueError(f'Insufficient complete trial windows: {key}')
            counts = cue_counts(recording, units, table.goCue_start_time.to_numpy(), half, cfg.bin_size_s)
        table['recording_id'], table['animal'], table['session'] = key, entry.animal, entry.session
        table['trial_row'] = np.arange(len(table))
        table['choice'], table['reward'] = table.animal_response.astype(int), table.rewarded.astype(int)
        table['choice_reward'] = 2 * table.choice + 1 - table.reward
        table.to_csv(directory / 'trials.csv', index=False)
        units.to_csv(directory / 'units.csv', index=False)
        np.savez_compressed(output / 'cache' / f'{key}.npz', counts=counts, identities=identities.numpy())
        records[key] = dict(counts=counts, identities=identities, units=units, trials=table,
                            source_identity=expected['source_identity'])
        tables.append(table)
        rows.append(dict(recording_id=key, animal=entry.animal, session=entry.session, units=len(units),
                         sua=int(units.decoder_label.eq('sua').sum()), mua=int(units.decoder_label.eq('mua').sum()),
                         trials=len(table), identity_windows=sum(window_counts), source_identity=expected['source_identity'],
                         identity_start_s=float(bounds[0, 0]), identity_stop_s=float(bounds[-1, 1])))
        print(f'Prepared {len(table)} complete cue ±{cfg.seconds_each_side:g}s trials', flush=True)
    pd.DataFrame(rows).to_csv(output / 'recordings.csv', index=False)
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(output / 'trials.csv', index=False)
    del model
    return records, combined, sha256(cfg.identity_checkpoint)


def batch_trials(records, table, indices, device):
    samples = [table.iloc[int(i)] for i in indices]
    size = max(len(records[row.recording_id]['units']) for row in samples)
    first = records[samples[0].recording_id]
    counts = torch.zeros(len(samples), size, first['counts'].shape[-1], device=device)
    identities = torch.zeros(len(samples), size, first['identities'].shape[-1], device=device)
    mask = torch.zeros(len(samples), size, dtype=torch.bool, device=device)
    for i, row in enumerate(samples):
        record = records[row.recording_id]
        n = len(record['units'])
        counts[i, :n] = torch.as_tensor(record['counts'][row.trial_row].astype(np.float32), device=device)
        identities[i, :n] = record['identities'].to(device)
        mask[i, :n] = True
    return counts, identities, mask


def load_prepared_run(cfg, output):
    """Reuse the exact fitted trials and frozen identities without duplicating spike caches."""
    import shutil

    source = Path(cfg.data_run)
    previous = torch.load(source / 'checkpoint.pt', map_location='cpu', weights_only=False)
    for field in ['bin_size_s', 'seconds_each_side']:
        if cfg[field] != previous['config'][field]:
            raise ValueError(f'Prepared data has different {field}')
    inventory = pd.read_csv(source / 'recordings.csv')
    if set(inventory.recording_id) != set(previous['identities']):
        raise ValueError('Prepared recording inventory and checkpoint differ')
    records, hashes = {}, []
    for entry in inventory.itertuples():
        key = entry.recording_id
        cache_path = source / 'cache' / f'{key}.npz'
        with np.load(cache_path) as cache:
            counts, identities = cache['counts'], torch.from_numpy(cache['identities'].copy())
        units = pd.read_csv(source / 'recordings' / key / 'units.csv')
        trials = pd.read_csv(source / 'recordings' / key / 'trials.csv')
        expected = previous['recordings'][key]
        if counts.shape != (len(trials), len(units), cfg.model.time_bins) or len(trials) < 3:
            raise ValueError(f'Invalid prepared count dimensions: {key}')
        if not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
            raise ValueError(f'Invalid prepared counts: {key}')
        if identities.shape != (len(units), cfg.model.dim) or not torch.equal(identities, previous['identities'][key]):
            raise ValueError(f'Frozen identity cache differs from checkpoint: {key}')
        if units.source_unit_row.to_list() != expected['source_unit_rows'] or entry.source_identity != expected['source_identity']:
            raise ValueError(f'Unit order or recording identity changed: {key}')
        if not np.array_equal(trials.trial_row, np.arange(len(trials))):
            raise ValueError(f'Prepared trial order is invalid: {key}')
        if not units.ccf_acronym.isin(['CP', 'ACB']).all() or not units.decoder_label.isin(['sua', 'mua']).all():
            raise ValueError(f'Unexpected unit selection: {key}')
        directory = output / 'recordings' / key
        directory.mkdir(parents=True)
        for name in ['units.csv', 'trials.csv']:
            shutil.copyfile(source / 'recordings' / key / name, directory / name)
        records[key] = dict(counts=counts, identities=identities, units=units, trials=trials,
                            source_identity=expected['source_identity'])
        hashes.append(dict(recording_id=key, cache_sha256=sha256(cache_path)))
    for name in ['recordings.csv', 'trials.csv']:
        shutil.copyfile(source / name, output / name)
    pd.DataFrame(hashes).to_csv(output / 'input_cache_hashes.csv', index=False)
    return records, sha256(source / 'checkpoint.pt')
