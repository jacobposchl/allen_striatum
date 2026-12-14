"""Restore a selective reconstruction run without changing its training objective."""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import build_model, checkpoint_run_dir
from src.experiments.reconstruction.pooled_data import load_cached


def validate_resume_config(cfg, saved):
    if saved.get('smoke') or saved['epoch'] < 1:
        raise ValueError('Resume requires a production checkpoint with completed epochs')
    if cfg.epochs <= saved['epoch']:
        raise ValueError('Target epochs must exceed the saved epoch')
    allowed = {'epochs', 'output', 'device', 'cpu_threads', 'method', 'resume_checkpoint'}
    current = OmegaConf.to_container(cfg, resolve=True)
    original = saved['config']
    changed = [key for key in set(current) | set(original)
               if key not in allowed and current.get(key) != original.get(key)]
    if changed:
        raise ValueError(f'Resume must preserve training settings; changed: {sorted(changed)}')
    for key in ['identity_model', 'identity_config', 'optimizer', 'identity_optimizer',
                'torch_rng_state', 'cuda_rng_states', 'history', 'data_fingerprint']:
        if key not in saved:
            raise ValueError(f'Checkpoint missing continuation state: {key}')


def prepare_resume(cfg, checkpoint):
    checkpoint = Path(checkpoint).resolve()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    validate_resume_config(cfg, saved)
    source = checkpoint_run_dir(checkpoint)
    output = Path(cfg.output)
    if output.resolve() == source.resolve():
        raise ValueError('Use a separate continuation output to preserve the source run')
    epoch = int(saved['epoch'])
    output.mkdir(parents=True, exist_ok=False)
    # These paths are only read during continuation; new checkpoints/metrics are local.
    for name in ['cache', 'recordings']:
        (output/name).symlink_to((source/name).resolve(), target_is_directory=True)
    shutil.copy2(source/'recordings.csv', output/'recordings.csv')
    for directory, pattern in [('epochs', 'epoch_*'), ('ckpt', 'epoch_*.pt')]:
        (output/directory).mkdir()
        for path in sorted((source/directory).glob(pattern)):
            if int(path.stem.split('_')[-1]) <= epoch:
                (output/directory/path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    for name in ['sampling_history.csv', 'neighbor_label_agreement.csv',
                 'session_neighbor_agreement.csv', 'neuron_geometry_history.csv']:
        table = pd.read_csv(source/name)
        table[table.epoch.le(epoch)].to_csv(output/name, index=False)
    pd.DataFrame(saved['history']).to_csv(output/'training_history.csv', index=False)
    records = load_cached(cfg, output)
    encoder = build_model(saved['identity_config']).to(cfg.device)
    encoder.projector.requires_grad_(False)
    encoder.attention_chunk_size = cfg.identity_attention_chunk_size
    contexts = {}
    for key, record in records.items():
        contexts[key] = np.load(output/'cache/identity_contexts'/f'{key}.npy', mmap_mode='r')
        if contexts[key].shape[1:] != (len(record['units']), encoder.time_bins):
            raise ValueError(f'Resume context/unit dimensions disagree for {key}')
    cfg.resume_checkpoint = str(checkpoint)
    return saved, records, encoder, contexts


def restore_training_state(saved, model, encoder, optimizer, identity_optimizer, device):
    model.load_state_dict(saved['model'], strict=True)
    encoder.load_state_dict(saved['identity_model'], strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    identity_optimizer.load_state_dict(saved['identity_optimizer'])
    # Restore RNG only after construction/loading, which consumes random values.
    torch.set_rng_state(saved['torch_rng_state'])
    if device == 'cuda':
        if len(saved['cuda_rng_states']) != torch.cuda.device_count():
            raise ValueError('CUDA device count differs from checkpoint RNG state')
        torch.cuda.set_rng_state_all(saved['cuda_rng_states'])
    expected = {'reconstruction': saved['epoch']*saved['config']['steps_per_epoch'],
                'neuron encoder': saved['epoch']}
    for name, opt in [('reconstruction', optimizer), ('neuron encoder', identity_optimizer)]:
        steps = {int(state['step']) for state in opt.state.values()}
        if steps != {expected[name]}:
            raise ValueError(f'Unexpected restored {name} optimizer steps: {steps}')
    print(f'Restored epoch {saved["epoch"]}: reconstruction step {expected["reconstruction"]}, '
          f'neuron encoder step {expected["neuron encoder"]}; optimizer moments and RNG restored.', flush=True)
