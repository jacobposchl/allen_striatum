"""Label-independent continuous windows with frozen recording-mean neuron identities."""
import hashlib

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.embeddings.region_classifier import load_embeddings


def temporal_partitions(n_bins, cfg):
    """Use fewer temporal blocks for short fragments; preserve disjoint full windows."""
    context, future = int(cfg.model.time_bins), int(cfg.model.forecast_bins)
    half_gap = int(np.ceil(cfg.split.gap_s / cfg.bin_size_s / 2))
    for blocks in range(int(cfg.split.blocks), 0, -1):
        rows = []
        edges = np.linspace(0, n_bins, blocks + 1).astype(int)
        for block, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
            first = low + int((high - low) * cfg.split.train_fraction)
            second = low + int((high - low) * (cfg.split.train_fraction + cfg.split.probe_fraction))
            bounds = [(low + (half_gap if block else 0), first - half_gap),
                      (first + half_gap, second - half_gap),
                      (second + half_gap, high - (half_gap if block < blocks - 1 else 0))]
            for partition, (a, b) in zip(['train', 'probe', 'test'], bounds):
                rows.append(dict(partition=partition, block=block, start_bin=a, stop_bin=b))
        frame = pd.DataFrame(rows)
        if (frame.stop_bin - frame.start_bin).min() >= context + future:
            return frame
    raise ValueError('Recording too short for disjoint training/probe/test forecast windows')


def load_records(cfg, output):
    source = resolve(cfg.identity_source)
    frame, vectors = load_embeddings(source)
    # The original forecast decoder takes unit-length identities. Preserve that
    # convention using the fixed pre-projector recording means, without refitting.
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    records, inventory = {}, []
    for key, units in frame.groupby('recording_id', sort=False):
        signature = OmegaConf.to_container(OmegaConf.load(source / 'cache' / key / 'extraction.yaml'))
        with Recording(resolve(cfg.recording_root) / f'{key}.h5') as recording:
            if recording.identity != signature['source_identity']:
                raise ValueError(f'Recording changed since identity extraction: {key}')
            if len(signature['intervals']) != 1:
                raise ValueError(f'Expected one continuous pre-opto interval: {key}')
            low, high = signature['intervals'][0]
            bins = int(np.floor((high - low) / cfg.bin_size_s))
            partitions = temporal_partitions(bins, cfg)
            edges = low + np.arange(bins + 1) * cfg.bin_size_s
            counts = np.empty((len(units), bins), dtype=np.uint16)
            for j, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row), low, edges[-1])
                values = np.diff(np.searchsorted(spikes, edges, side='left'))
                if values.max(initial=0) > np.iinfo(np.uint16).max:
                    raise ValueError('Spike count overflow')
                counts[j] = values
            identities = vectors[units.index].copy()
            digest = hashlib.sha256(identities.tobytes()).hexdigest()
            train = partitions[partitions.partition.eq('train')]
            mean = sum(counts[:, r.start_bin:r.stop_bin].sum(1, dtype=np.float64) for r in train.itertuples())
            mean /= (train.stop_bin - train.start_bin).sum()
            record = dict(counts=counts, identities=identities, identity_sha256=digest,
                          units=units.reset_index(drop=True), partitions=partitions, start_source_s=low,
                          train_mean=mean.astype(np.float32), source_identity=recording.identity,
                          identity_checkpoint_sha256=signature['checkpoint_sha256'])
            records[key] = record
            directory = output / 'recordings' / key
            directory.mkdir(parents=True, exist_ok=True)
            record['units'].to_csv(directory / 'units.csv', index=False)
            partitions.assign(start_source_s=low + partitions.start_bin * cfg.bin_size_s,
                              stop_source_s=low + partitions.stop_bin * cfg.bin_size_s).to_csv(directory / 'partitions.csv', index=False)
            inventory.append(dict(recording_id=key, units=len(units), seconds=bins * cfg.bin_size_s,
                                  temporal_blocks=partitions.block.nunique(), trials_available=recording.availability['trials'],
                                  identity_sha256=digest))
            print(f'Loaded {key}: {len(units)} units, {bins * cfg.bin_size_s:.1f}s', flush=True)
    pd.DataFrame(inventory).to_csv(output / 'recordings.csv', index=False)
    return records


def window_starts(record, cfg, partition, rng=None, stride=None):
    width = cfg.model.time_bins + cfg.model.forecast_bins
    stride = int(stride or cfg.model.time_bins)
    starts = []
    for row in record['partitions'].query('partition == @partition').itertuples():
        last = row.stop_bin - width
        offset = 0 if rng is None else int(rng.integers(min(stride, last - row.start_bin + 1)))
        starts.extend(range(row.start_bin + offset, last + 1, stride))
    values = np.asarray(starts, dtype=int)
    if rng is not None:
        rng.shuffle(values)
    return values


def make_batch(record, starts, cfg, rng=None):
    from src.training.sampling import sample_population
    selections = [np.arange(len(record['units'])) if rng is None else
                  sample_population(len(record['units']), cfg.sampling.min_unit_fraction, rng) for _ in starts]
    width = max(map(len, selections))
    context = np.zeros((len(starts), width, cfg.model.time_bins), dtype=np.float32)
    future = np.zeros((len(starts), width, cfg.model.forecast_bins), dtype=np.float32)
    identity = np.zeros((len(starts), width, cfg.model.dim), dtype=np.float32)
    mask = np.zeros((len(starts), width), dtype=bool)
    for i, (start, units) in enumerate(zip(starts, selections)):
        end = int(start) + cfg.model.time_bins
        if not any(r.start_bin <= start and end + cfg.model.forecast_bins <= r.stop_bin
                   for r in record['partitions'].itertuples()):
            raise ValueError('Window crosses a partition boundary')
        context[i, :len(units)] = record['counts'][units, start:end]
        future[i, :len(units)] = record['counts'][units, end:end + cfg.model.forecast_bins]
        identity[i, :len(units)] = record['identities'][units]
        mask[i, :len(units)] = True
    return tuple(torch.as_tensor(x, device=cfg.device) for x in (context, identity, mask, future))
