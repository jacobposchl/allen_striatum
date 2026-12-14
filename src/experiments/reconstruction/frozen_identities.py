"""Average every complete 20-second behavior window with a frozen NuCLR model."""
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_model, checkpoint_signature
from src.data.dataset import BrainsetsDataset
from src.training.sampling import session_starts, dense_window


@torch.inference_mode()
def export_identities(cfg, records, output):
    model, settings, saved = load_model(cfg.identity_checkpoint, device=cfg.device)
    model.requires_grad_(False)
    source = OmegaConf.create(settings)
    dataset = BrainsetsDataset(source.data, source.get('cohort'))
    if dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Frozen encoder data fingerprint changed')
    if float(source.sampling.duration) != 20.0:
        raise ValueError('Expected the chosen 20-second identity encoder')
    directory = output / 'frozen_identities'
    directory.mkdir()
    counts, windows = [], []
    duration, dt = float(source.sampling.duration), float(source.sampling.bin_size)
    n_bins = round(duration / dt)
    for key in dataset.keys():
        view = dataset.load_session(*key)
        try:
            date = str(view.session)[:10]
            if date not in records:
                continue
            units = records[date]['units']
            source_rows = view.units.source_unit_row.to_numpy()
            if not np.array_equal(source_rows, units.source_unit_row.to_numpy()):
                raise ValueError(f'Neuron selection/order mismatch for {date}')
            if not np.array_equal(view.units.id.to_numpy(), units.id.to_numpy()):
                raise ValueError(f'Neuron identity mismatch for {date}')
            starts = session_starts(view, duration)
            if not len(starts):
                raise ValueError(f'No complete identity context windows for {date}')
            total = np.zeros((view.n_units, source.model.dim), dtype=np.float64)
            spike_counts = np.zeros(view.n_units, dtype=np.int64)
            selected = np.arange(view.n_units)
            for a in range(0, len(starts), cfg.identity_batch_size):
                batch = []
                for start in starts[a:a+cfg.identity_batch_size]:
                    active, values = view.make_view(float(start), duration, dt)
                    dense = dense_window(active, values, selected, n_bins)
                    batch.append(dense)
                    spike_counts += dense.sum(-1).astype(np.int64)
                tensor = torch.from_numpy(np.stack(batch)).to(cfg.device)
                with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                    embedding = model(tensor).embedding
                total += embedding.float().cpu().numpy().sum(axis=0, dtype=np.float64)
            identity = (total / len(starts)).astype(np.float32)
            if not np.isfinite(identity).all():
                raise ValueError('Nonfinite frozen identities')
            np.savez_compressed(directory / f'{date}.npz', embeddings=identity,
                source_unit_row=source_rows, source_window_starts_s=starts+view.origin_s)
            records[date]['pooled_identity'] = torch.from_numpy(identity)
            table = units[['id', 'source_unit_row', 'label', 'ccf_acronym']].copy()
            table['session'] = date
            table['windows'] = len(starts)
            table['context_rate_hz'] = spike_counts/(len(starts)*duration)
            counts.append(table)
            windows.extend(dict(session=date, start_s=float(t+view.origin_s), duration_s=duration) for t in starts)
            print(f'Frozen identities {date}: {view.n_units} units × {len(starts)} windows; all windows included', flush=True)
        finally:
            view.close()
    if any('pooled_identity' not in r for r in records.values()):
        raise ValueError('Missing frozen identities for one or more recordings')
    pd.concat(counts, ignore_index=True).to_csv(directory/'units.csv', index=False)
    pd.DataFrame(windows).to_csv(directory/'windows.csv', index=False)
    cfg.identity_source_sha256 = checkpoint_signature(cfg.identity_checkpoint)
    del model
    if cfg.device == 'cuda':
        torch.cuda.empty_cache()
