"""Full-session means and memory-bounded replay of their nuCLR gradients."""
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import build_model, load_model
from src.data.dataset import BrainsetsDataset
from src.training.sampling import session_starts, dense_window


def prepare_contexts(cfg, records, output):
    if cfg.get('identity_checkpoint'):
        encoder, settings, saved = load_model(cfg.identity_checkpoint, device=cfg.device)
        source = OmegaConf.create(settings)
        dataset = BrainsetsDataset(source.data, source.get('cohort'))
        fingerprint = saved['data_fingerprint']
    else:
        source = cfg.identity
        settings = OmegaConf.to_container(source, resolve=True)
        dataset = BrainsetsDataset(source.data, source.get('cohort'))
        fingerprint = dataset.fingerprint
        encoder = build_model(source).to(cfg.device)
    if dataset.fingerprint != fingerprint or float(source.sampling.duration) != 20:
        raise ValueError('Identity checkpoint must match the current cohort and 20-second windows')
    encoder.projector.requires_grad_(False)  # Pre-projector features define neuron identity.
    encoder.attention_chunk_size = cfg.identity_attention_chunk_size
    directory = output/'cache'/'identity_contexts'
    directory.mkdir()
    contexts, window_rows = {}, []
    for key in dataset.keys():
        view = dataset.load_session(*key)
        try:
            date = str(view.session)[:10]
            if date not in records:
                continue
            units = records[date]['units']
            for column in ['id', 'source_unit_row']:
                if not np.array_equal(view.units[column], units[column]):
                    raise ValueError(f'Identity cohort/order mismatch: {date}, {column}')
            starts = session_starts(view, float(source.sampling.duration))
            if not len(starts):
                raise ValueError(f'No identity windows for {date}')
            path = directory/f'{date}.npy'
            counts = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint16,
                shape=(len(starts), view.n_units, encoder.time_bins))
            for i, start in enumerate(starts):
                active, values = view.make_view(float(start), float(source.sampling.duration),
                                               float(source.sampling.bin_size))
                dense = dense_window(active, values, np.arange(view.n_units), encoder.time_bins)
                if dense.max() > np.iinfo(np.uint16).max:
                    raise ValueError('Context counts exceed cache precision')
                counts[i] = dense
                window_rows.append(dict(session=date, start_s=float(start+view.origin_s), duration_s=20.))
            counts.flush()
            del counts
            contexts[date] = np.load(path, mmap_mode='r')
            print(f'Identity context {date}: {len(starts)} complete windows, {view.n_units} neurons', flush=True)
        finally:
            view.close()
    if set(contexts) != set(records):
        raise ValueError('Missing identity context for a recording')
    pd.DataFrame(window_rows).to_csv(directory/'windows.csv', index=False)
    return encoder, contexts, settings, fingerprint


def batches(windows, batch_size, device):
    for start in range(0, len(windows), batch_size):
        yield torch.from_numpy(np.array(windows[start:start+batch_size], dtype=np.float32)).to(device)


@torch.no_grad()
def session_means(encoder, contexts, batch_size, device):
    """Include silent windows; dropout is disabled in both passes for exact replay."""
    encoder.eval()
    means = {}
    for key, windows in contexts.items():
        total = torch.zeros((windows.shape[1], encoder.dim), device=device, dtype=torch.float64)
        for counts in batches(windows, batch_size, device):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                embedding = encoder.encode(counts)
            total += embedding.double().sum(0)
        means[key] = (total/len(windows)).float().detach().requires_grad_(True)
    return means


def replay_mean_gradients(encoder, contexts, means, batch_size, device, divisor):
    """Chain rule: dL/dtheta = sum_w (dL/dmean)/W * d embedding_w/dtheta.

    The encoder stays fixed throughout the epoch. Reconstruction updates per
    minibatch; the encoder gets one update using their mean accumulated gradient.
    Only one context batch's computation graph is retained at a time.
    """
    encoder.eval()
    for key, windows in contexts.items():
        if means[key].grad is None:
            continue
        gradient = means[key].grad.detach()/(len(windows)*divisor)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f'Nonfinite identity gradient: {key}')
        for counts in batches(windows, batch_size, device):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                embedding = encoder.encode(counts)
            (embedding.float()*gradient[None]).sum().backward()
