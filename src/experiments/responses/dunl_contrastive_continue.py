"""Resume the pilot, track validation at checkpoints, and compare final embeddings."""
import hashlib
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import resolve
from src.models.dunl_contrastive import DUNLContrastive
from src.experiments.responses.dunl_contrastive_matching import setup, evaluation_pairs
from src.experiments.responses.dunl_contrastive_train import features, train_epoch, evaluate, training_state
from src.experiments.responses.dunl_contrastive_evaluate import neuron_profiles, functional_prediction, aggregate


def restore_training(model, optimizer, checkpoint, sessions, anchors, rng, validation, cfg):
    if 'optimizer_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        rng.bit_generator.state = checkpoint['numpy_rng_state']
        anchors[:] = checkpoint['anchors']
        torch.set_rng_state(checkpoint['torch_rng_state'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])
        return dict(method='saved_complete_training_state', maximum_weight_difference=0.)
    # The original pilot saved only weights. Reproduce its short trajectory and
    # accept the recovered AdamW/RNG states only if every weight matches exactly.
    print(f'Recovering optimizer state by replaying epochs 1–{checkpoint["epoch"]}.', flush=True)
    original = OmegaConf.create(checkpoint['config'])
    evaluate(model, sessions, validation, original)
    for epoch in range(1, checkpoint['epoch']+1):
        loss, _ = train_epoch(model, optimizer, sessions, anchors, rng, original)
        evaluate(model, sessions, validation, original)
        if epoch % 5 == 0:
            print(f'Replay epoch {epoch}: loss {loss:.6f}.', flush=True)
    difference = max(float((value.cpu()-checkpoint['state_dict'][key]).abs().max())
        for key, value in model.state_dict().items())
    if difference == 0:
        print('Exact replay verified against every saved weight; AdamW and RNG states recovered.', flush=True)
        return dict(method='exact_verified_replay', maximum_weight_difference=difference)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.state.clear()
    torch.manual_seed(cfg.seed+checkpoint['epoch'])
    torch.cuda.manual_seed_all(cfg.seed+checkpoint['epoch'])
    rng.bit_generator.state = np.random.default_rng(cfg.seed+checkpoint['epoch']).bit_generator.state
    anchors.sort()
    print(f'Replay differed by {difference:.3g}; restoring original saved weights with fresh AdamW state.', flush=True)
    return dict(method='weights_restored_optimizer_reset', maximum_weight_difference=difference)


def run(cfg, sessions, units):
    output, resume_path = resolve(cfg.output), resolve(cfg.resume_checkpoint)
    checkpoint = torch.load(resume_path, map_location='cpu', weights_only=False)
    if checkpoint['epoch'] >= cfg.epochs:
        raise ValueError('Final epoch must be later than the source checkpoint')
    if checkpoint['config']['resolved']['feature_fingerprint'] != cfg.resolved.feature_fingerprint:
        raise ValueError('Resume checkpoint and current frozen features differ')
    for section in ['model', 'matching', 'training']:
        if OmegaConf.to_container(cfg[section]) != checkpoint['config'][section]:
            raise ValueError(f'Continuation changes {section}; exact recovery requires the original settings')
    if (output/'checkpoints').exists() and any((output/'checkpoints').glob('*.pt')):
        raise FileExistsError('Continuation output already contains checkpoints; choose a fresh output directory')
    (output/'checkpoints').mkdir(exist_ok=True)
    (output/'embeddings').mkdir(exist_ok=True)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.set_float32_matmul_precision('high')
    rng = np.random.default_rng(cfg.seed)
    setup(sessions, cfg).to_csv(output/'matching_support.csv', index=False)
    mean, scale = features(sessions)
    np.testing.assert_array_equal(mean, checkpoint['feature_mean'])
    np.testing.assert_array_equal(scale, checkpoint['feature_scale'])
    model = DUNLContrastive(cfg.model).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
    validation = evaluation_pairs(sessions, cfg, 'validation')
    test = evaluation_pairs(sessions, cfg, 'test')
    anchors = [(index, trial) for index, session in enumerate(sessions) for trial in session['train_indices']]
    started = time.monotonic()
    recovery = restore_training(model, optimizer, checkpoint, sessions, anchors, rng, validation, cfg)
    cfg.resolved.continuation = dict(recovery, source_checkpoint=str(resume_path),
        source_checkpoint_sha256=hashlib.sha256(resume_path.read_bytes()).hexdigest(),
        initial_epoch=int(checkpoint['epoch']), final_epoch=int(cfg.epochs),
        checkpoint_interval=int(cfg.checkpoint_interval), additional_epochs=int(cfg.epochs-checkpoint['epoch']),
        checkpoint_selection='Fixed final epoch for final test; validation tracked at every saved checkpoint',
        similarity='Cosine of standardized, unit-normalized pre-projection condition profiles; Ward uses Euclidean vectors')
    OmegaConf.save(cfg, output/'config.yaml')
    prior_output = resolve(checkpoint['config']['output'])
    history = checkpoint.get('history') or pd.read_csv(prior_output/'training_history.csv').to_dict('records')
    history = [row for row in history if row['epoch'] <= checkpoint['epoch']]
    initial_elapsed = history[-1]['elapsed_s']
    metrics, validation_by_animal = [], []

    def save_checkpoint(epoch, valid):
        path = output/'checkpoints'/f'epoch_{epoch:03d}.pt'
        torch.save(training_state(model, optimizer, rng, anchors, epoch, cfg, mean, scale, history), path)
        without_background = evaluate(model, sessions, validation, cfg, 'without_background')
        profiles = neuron_profiles(model, sessions, units, cfg)
        np.savez_compressed(output/'embeddings'/f'epoch_{epoch:03d}.npz',
            learned=profiles['learned'], unit_index=units.unit_index.to_numpy())
        scores, _ = functional_prediction(sessions, units, profiles, cfg, split='validation')
        summary = scores[scores.scope.eq('all_recordings')].groupby('method').mse.mean()
        relative = 100*(summary.contrastive/summary.DUNL-1)
        metrics.append(dict(epoch=epoch, validation_loss=valid.loss.mean(),
            validation_identity_accuracy=valid.accuracy.mean(),
            validation_without_background_accuracy=without_background.accuracy.mean(),
            validation_contrastive_neighbor_mse=summary.contrastive,
            validation_DUNL_neighbor_mse=summary.DUNL,
            validation_background_neighbor_mse=summary.background,
            neighbor_error_change_vs_DUNL_percent=relative))
        validation_by_animal.append(aggregate(scores, ['scope', 'method', 'animal']).assign(epoch=epoch))
        pd.DataFrame(metrics).to_csv(output/'checkpoint_validation.csv', index=False)
        pd.concat(validation_by_animal).to_csv(output/'checkpoint_validation_by_animal.csv', index=False)
        print(f'Checkpoint {epoch:02d}: validation loss {valid.loss.mean():.4f}; identity {valid.accuracy.mean():.1%}; '
            f'without background {without_background.accuracy.mean():.1%}; '
            f'functional neighbor error vs DUNL {relative:+.3f}%; elapsed {(time.monotonic()-started)/60:.1f} min.', flush=True)
        return profiles

    save_checkpoint(checkpoint['epoch'], evaluate(model, sessions, validation, cfg))
    for epoch in range(checkpoint['epoch']+1, cfg.epochs+1):
        loss, accuracy = train_epoch(model, optimizer, sessions, anchors, rng, cfg)
        valid = evaluate(model, sessions, validation, cfg)
        history.append(dict(epoch=epoch, train_loss=loss, train_accuracy=accuracy,
            validation_loss=valid.loss.mean(), validation_accuracy=valid.accuracy.mean(),
            elapsed_s=initial_elapsed+time.monotonic()-started))
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        if epoch % cfg.checkpoint_interval == 0 or epoch == cfg.epochs:
            profiles = save_checkpoint(epoch, valid)
    (output/'model.pt').symlink_to(f'checkpoints/epoch_{cfg.epochs:03d}.pt')
    identity = pd.concat([evaluate(model, sessions, test, cfg, mode) for mode in
        ['full', 'without_background', 'without_codes', 'background_only']], ignore_index=True)
    identity.to_csv(output/'test_identity_scores.csv', index=False)
    functional, neighbors = functional_prediction(sessions, units, profiles, cfg)
    functional.to_csv(output/'functional_neighbor_scores.csv', index=False)
    aggregate(functional, ['scope', 'method']).to_csv(output/'functional_neighbor_summary.csv', index=False)
    aggregate(functional, ['scope', 'method', 'animal']).to_csv(output/'functional_neighbor_by_animal.csv', index=False)
    np.savez_compressed(output/'neuron_profiles.npz', **profiles, **neighbors, unit_index=units.unit_index.to_numpy())
    for sorting in ['sua', 'mua']:
        ids = units.loc[units.decoder_label.str.lower().eq(sorting), 'unit_index']
        aggregate(functional[functional.unit_index.isin(ids)], ['scope', 'method']).to_csv(
            output/f'functional_neighbor_{sorting}.csv', index=False)
    from src.experiments.responses.dunl_contrastive_similarity import plot_results
    plot_results(cfg)
    print('Final test identity retrieval: '+str(identity.groupby('mode').accuracy.mean().round(4).to_dict()), flush=True)
    print('Final test functional neighbors: '+str(functional.groupby(['scope', 'method']).mse.mean().round(5).to_dict()), flush=True)
    print(f'Finished continuation through epoch {cfg.epochs}: {output}', flush=True)
