"""Ten-epoch contrastive pilot and held-out diagnostics."""
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import resolve
from src.models.dunl_contrastive import DUNLContrastive, identity_loss
from src.experiments.responses.dunl_contrastive_matching import setup, matching_audit, evaluation_pairs


def features(sessions):
    means, seconds, sizes = [], [], []
    for session in sessions:
        x = np.empty((*session['counts'].shape[:2], 10, session['counts'].shape[-1]), np.float32)
        x[:, :, :8] = session['contributions']
        x[:, :, 8] = np.log(np.maximum(session['background'], 1e-5))[None]
        x[:, :, 9] = session['log_gain'][:, :, None]
        train = session['trials'].split.eq('train').to_numpy()
        # Each unit contributes equally, regardless of recording trial count.
        means.append(x[train].mean((0, 3)).sum(0))
        seconds.append((x[train]**2).mean((0, 3)).sum(0))
        sizes.append(x.shape[1])
        session['features'] = x
    mean = np.sum(means, 0)/sum(sizes)
    scale = np.sqrt(np.maximum(np.sum(seconds, 0)/sum(sizes)-mean**2, .01))
    for session in sessions:
        x = session.pop('features')
        x = np.clip((x-mean[None, None, :, None])/scale[None, None, :, None], -8, 8)
        session['features_gpu'] = torch.as_tensor(x, device='cuda')
    return mean, scale


def batch(sessions, pairs, cfg):
    neurons = max(len(pair[3]) for pair in pairs)
    x = torch.zeros(len(pairs), neurons, 10, 110, device='cuda')
    y = torch.zeros_like(x)
    mask = torch.zeros(len(pairs), neurons, dtype=torch.bool, device='cuda')
    for row, (session, anchor, partner, selected) in enumerate(pairs):
        n = len(selected)
        selected = torch.as_tensor(selected, device='cuda')
        values = sessions[session]['features_gpu']
        x[row, :n] = values[anchor, selected]
        y[row, :n] = values[partner, selected]
        mask[row, :n] = True
    return x, y, mask


def augment(values, cfg):
    keep = (torch.rand(*values.shape[:2], device=values.device) >= cfg.training.background_dropout)
    values[:, :, 8] *= keep[:, :, None]
    values += torch.randn_like(values)*cfg.training.input_noise
    return values


def train_epoch(model, optimizer, sessions, anchors, rng, cfg):
    model.train()
    rng.shuffle(anchors)
    sampled = []
    for index, anchor in anchors:
        partition = sessions[index]['partitions'][rng.integers(cfg.matching.partitions)]
        candidates = partition['neighbors']['hybrid'][anchor]
        selected = rng.choice(partition['target'], min(len(partition['target']), cfg.training.neurons_per_pair), replace=False)
        sampled.append((index, anchor, rng.choice(candidates[candidates >= 0]), selected))
    total_loss = total_accuracy = total_weight = 0.
    for first in range(0, len(sampled), cfg.training.pairs_per_batch):
        x, y, mask = batch(sessions, sampled[first:first+cfg.training.pairs_per_batch], cfg)
        optimizer.zero_grad(set_to_none=True)
        _, a = model(augment(x, cfg), mask)
        _, b = model(augment(y, cfg), mask)
        loss, accuracy = identity_loss(a, b, mask, cfg.training.temperature)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite contrastive loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.clip_gradient)
        optimizer.step()
        weight = int(mask.sum())
        total_loss += float(loss.detach())*weight
        total_accuracy += float(accuracy)*weight
        total_weight += weight
    return total_loss/total_weight, total_accuracy/total_weight


def training_state(model, optimizer, rng, anchors, epoch, cfg, mean, scale, history):
    return dict(state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        numpy_rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state(),
        cuda_rng_states=torch.cuda.get_rng_state_all(), anchors=list(anchors), epoch=epoch,
        config=OmegaConf.to_container(cfg), feature_mean=mean, feature_scale=scale, history=history)


@torch.no_grad()
def evaluate(model, sessions, pairs, cfg, mode='full'):
    model.eval()
    results = []
    for first in range(0, len(pairs), cfg.training.pairs_per_batch):
        local = pairs[first:first+cfg.training.pairs_per_batch]
        x, y, mask = batch(sessions, local, cfg)
        if mode == 'without_background':
            x[:, :, 8] = 0
            y[:, :, 8] = 0
        elif mode == 'background_only':
            x[:, :, :8] = y[:, :, :8] = 0
            x[:, :, 9] = y[:, :, 9] = 0
        elif mode == 'without_codes':
            x[:, :, :8] = y[:, :, :8] = 0
        _, a = model(x, mask)
        _, b = model(y, mask)
        for row, pair in enumerate(local):
            m = mask[row:row+1]
            loss, accuracy = identity_loss(a[row:row+1], b[row:row+1], m, cfg.training.temperature)
            results.append(dict(recording_file=sessions[pair[0]]['recording_file'], anchor=int(pair[1]),
                mode=mode, loss=float(loss), accuracy=float(accuracy), chance=1/len(pair[3]), neurons=len(pair[3])))
    return pd.DataFrame(results)


def run(cfg, sessions, units):
    output = resolve(cfg.output)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_float32_matmul_precision('high')
    started = time.monotonic()
    print('Constructing hybrid matches with rotating, disjoint neuron subsets.', flush=True)
    support = setup(sessions, cfg)
    support.to_csv(output/'matching_support.csv', index=False)
    audit = matching_audit(sessions, cfg)
    audit.to_csv(output/'matching_unit_scores.csv', index=False)
    print('Matching audit (test normalized MSE): '+str(audit[audit.split.eq('test')].groupby('method').mse.mean().round(5).to_dict()), flush=True)
    feature_mean, feature_scale = features(sessions)
    model = DUNLContrastive(cfg.model).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
    validation = evaluation_pairs(sessions, cfg, 'validation')
    test = evaluation_pairs(sessions, cfg, 'test')
    anchors = [(index, trial) for index, session in enumerate(sessions) for trial in session['train_indices']]
    history = []
    initial = evaluate(model, sessions, validation, cfg)
    history.append(dict(epoch=0, train_loss=np.nan, train_accuracy=np.nan,
        validation_loss=initial.loss.mean(), validation_accuracy=initial.accuracy.mean(),
        elapsed_s=time.monotonic()-started))
    for epoch in range(1, cfg.epochs+1):
        train_loss, train_accuracy = train_epoch(model, optimizer, sessions, anchors, rng, cfg)
        valid = evaluate(model, sessions, validation, cfg)
        history.append(dict(epoch=epoch, train_loss=train_loss,
            train_accuracy=train_accuracy, validation_loss=valid.loss.mean(),
            validation_accuracy=valid.accuracy.mean(), elapsed_s=time.monotonic()-started))
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        print(f'Epoch {epoch:2d}/{cfg.epochs}: train loss {train_loss:.3f}; '
            f'validation loss {valid.loss.mean():.3f}, identity retrieval {valid.accuracy.mean():.1%}; '
            f'elapsed {(time.monotonic()-started)/60:.1f} min.', flush=True)
    torch.save(training_state(model, optimizer, rng, anchors, cfg.epochs, cfg,
        feature_mean, feature_scale, history), output/'model.pt')
    scores = pd.concat([evaluate(model, sessions, test, cfg, mode) for mode in
        ['full', 'without_background', 'without_codes', 'background_only']], ignore_index=True)
    scores.to_csv(output/'test_identity_scores.csv', index=False)
    print('Test identity retrieval: '+str(scores.groupby('mode').accuracy.mean().round(4).to_dict()), flush=True)
    from src.experiments.responses.dunl_contrastive_evaluate import discovery_evaluation
    discovery_evaluation(model, sessions, units, cfg, pd.DataFrame(history), audit, scores)
    print(f'Finished ten-epoch pilot in {(time.monotonic()-started)/60:.1f} min. Results: {output}', flush=True)


def evaluate_saved(cfg, sessions, units):
    output = resolve(cfg.output)
    checkpoint = torch.load(output/'model.pt', map_location='cpu', weights_only=False)
    if checkpoint['config']['resolved']['feature_fingerprint'] != cfg.resolved.feature_fingerprint:
        raise ValueError('Checkpoint features differ from the current cache')
    mean, scale = features(sessions)
    np.testing.assert_allclose(mean, checkpoint['feature_mean'])
    np.testing.assert_allclose(scale, checkpoint['feature_scale'])
    model = DUNLContrastive(cfg.model).cuda()
    model.load_state_dict(checkpoint['state_dict'])
    from src.experiments.responses.dunl_contrastive_evaluate import discovery_evaluation
    discovery_evaluation(model, sessions, units, cfg, pd.read_csv(output/'training_history.csv'),
        pd.read_csv(output/'matching_unit_scores.csv'), pd.read_csv(output/'test_identity_scores.csv'))
