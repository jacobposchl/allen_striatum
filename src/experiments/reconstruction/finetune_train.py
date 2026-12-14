"""Alternate shared reconstruction steps and exact full-session nuCLR updates."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from src.common.checkpoints import checkpoint_signature
from src.data.io import require_compute
from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction
from src.training.pooled_geometry import masked_error, reconstruction_geometry_loss
from src.training.cross_session_geometry import trial_substitution_harm, neuron_substitution_harm
from src.experiments.reconstruction.frozen_train import mixed_session_steps
from src.experiments.reconstruction.pooled_data import prepare, response_masks
from src.experiments.reconstruction.pooled_evaluate import evaluate, get_batch
from src.experiments.reconstruction.pooled_plots import loss_plot, write_gallery
from src.experiments.reconstruction.frozen_neighbors import update_neighbors
from src.experiments.reconstruction.finetune_identities import prepare_contexts, session_means, replay_mean_gradients


def run(cfg, smoke=False):
    require_compute()
    if cfg.epochs < 1 or cfg.evaluation_every < 1 or cfg.sessions_per_step != 2:
        raise ValueError('Invalid epoch settings or mixed-session batch configuration')
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_float32_matmul_precision('high')
    # Forward without a graph and replay with a graph must use the same attention path.
    torch.backends.mha.set_fastpath_enabled(False)
    if cfg.get('initial_reconstruction'):
        raise ValueError('This runner initializes reconstruction from scratch; remove initial_reconstruction')
    cfg.identity_source_sha256 = checkpoint_signature(cfg.identity_checkpoint)
    cfg.method = dict(
        identity='Trainable 20-second CP/ACB nuCLR; all complete nonoverlapping eligible behavior windows, including silent windows, averaged before deterministic layer normalization. No neuron lookup or trainable identity adapter.',
        optimization='Trial encoder/decoder update each mixed-session minibatch. NuCLR is fixed within an epoch; accumulate raw-mean gradients, replay every context window, then take one nuCLR AdamW step on the mean minibatch gradient. Dropout disabled for identity means and replay; trial encoder retains 25% dropout.',
        geometry='Detached symmetric excess reconstruction harm supervises both neuron and trial distance rankings. Neuron donors and trial donors span recordings; swapping neurons holds recipient trial states fixed.',
        initialization='Fresh randomly initialized shared trial encoder and decoder, seeded independently after loading nuCLR. Both AdamW optimizers start empty. Only nuCLR uses pretrained weights, from the original 10-epoch CP/ACB checkpoint.',
        evaluation='Same 1016 CP/ACB neurons, 4726 fitted trials, and fixed diagnostic masks. Evaluate after updated identity means are recomputed; cosine 15-neighbor label agreement every five epochs. Not held-out generalization.')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'cache').mkdir(); (output/'ckpt').mkdir()
    records = prepare(cfg, output)
    encoder, contexts, identity_config, fingerprint = prepare_contexts(cfg, records, output)
    OmegaConf.save(cfg, output/'config.yaml')
    # The existing reconstruction class consumes supplied identities directly in forward;
    # its frozen static_codes helper is deliberately not used on this gradient path.
    torch.manual_seed(cfg.seed)
    model = FrozenIdentityReconstruction(cfg.backbone, **OmegaConf.to_container(cfg.model)).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate,
                                 weight_decay=cfg.optimizer.weight_decay)
    if optimizer.state:
        raise RuntimeError('Fresh reconstruction optimizer unexpectedly contains state')
    identity_parameters = [p for p in encoder.parameters() if p.requires_grad]
    identity_optimizer = torch.optim.AdamW(identity_parameters, lr=cfg.optimizer.identity_learning_rate,
                                          weight_decay=cfg.optimizer.weight_decay)
    if any(isinstance(m, torch.nn.Embedding) for m in model.modules()):
        raise ValueError('Unexpected neuron/session lookup parameters')
    for index, record in enumerate(records.values()):
        record['diagnostic_mask'] = response_masks(record['targets'].shape,
            cfg.masking.fraction, cfg.masking.block_bins, cfg.seed+10000+index)
    means = session_means(encoder, contexts, cfg.identity_batch_size, cfg.device)
    history, evaluated = [], []
    start_time = time.monotonic()
    confirmed_reconstruction = confirmed_neuron = False
    if not smoke:
        torch.save(dict(epoch=0, model=model.state_dict(), optimizer=optimizer.state_dict(),
            identity_model=encoder.state_dict(), identity_optimizer=identity_optimizer.state_dict(),
            config=OmegaConf.to_container(cfg, resolve=True), smoke=False), output/'ckpt'/'epoch_0000.pt')
        identities = {key: F.layer_norm(mean.detach(), (encoder.dim,)) for key, mean in means.items()}
        scores = evaluate(model, records, cfg, output, 0, make_plots=False, static_identities=identities)
        scores.update(update_neighbors(output, 0))
        history.append(dict(epoch=0, reconstruction_loss=np.nan, trial_geometry_loss=np.nan,
                            neuron_geometry_loss=np.nan, elapsed_s=time.monotonic()-start_time, **scores))
    for epoch in range(1, (1 if smoke else cfg.epochs)+1):
        epoch_start = time.monotonic()
        model.train()
        rng = np.random.default_rng(cfg.seed+epoch)
        masks = {key: response_masks(r['targets'].shape, cfg.masking.fraction,
            cfg.masking.block_bins, cfg.seed+100*epoch+i)
            for i, (key, r) in enumerate(records.items())}
        work = mixed_session_steps(records, cfg.batch_size, rng)
        if smoke:
            work = work[:2]
        totals = dict(reconstruction_loss=0., trial_geometry_loss=0., neuron_geometry_loss=0.)
        total = 0
        for step_index, step in enumerate(work):
            optimizer.zero_grad(set_to_none=True)
            states, groups, terms, sizes, weights = [], [], [], [], []
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                for key, rows in step:
                    record = records[key]
                    neurons = torch.from_numpy(np.sort(rng.choice(len(record['units']),
                        min(cfg.max_units_per_batch, len(record['units'])), replace=False)))
                    identity = F.layer_norm(means[key], (encoder.dim,))[neurons.to(cfg.device)]
                    hidden = masks[key][rows][:, neurons].to(cfg.device)
                    targets = record['targets'][rows][:, neurons].to(cfg.device)
                    weight = record['weights'][rows].to(cfg.device)
                    prediction, trial = model(*get_batch(record, rows, cfg.device, neurons), hidden,
                                               identity, cfg.data.bin_size_s)
                    terms.append(masked_error(prediction, targets, hidden, weight)*len(rows))
                    states.append(trial); sizes.append(len(rows)); weights.append(weight)
                    selected = torch.as_tensor(np.sort(rng.choice(len(neurons),
                        min(cfg.geometry.neurons_per_batch, len(neurons)), replace=False)), device=cfg.device)
                    groups.append((identity[selected], targets[:, selected], hidden[:, selected]))
                state = torch.cat(states)
                reconstruction = sum(terms)/sum(sizes)
                trial_geometry, _ = reconstruction_geometry_loss(state,
                    trial_substitution_harm(model, groups, state), cfg.geometry)
                neuron_geometry, _ = reconstruction_geometry_loss(torch.cat([g[0] for g in groups]),
                    neuron_substitution_harm(model, groups, state, weights), cfg.geometry)
                loss = reconstruction + cfg.geometry.trial_weight*trial_geometry + cfg.geometry.neuron_weight*neuron_geometry
            if not confirmed_reconstruction or not confirmed_neuron:
                leaves = [means[key] for key, _ in step]
                for term, name in [(reconstruction, 'reconstruction'), (neuron_geometry, 'neuron')]:
                    gradients = torch.autograd.grad(term, leaves, retain_graph=True)
                    nonzero = sum(float(g.norm()) for g in gradients) > 0
                    if name == 'reconstruction':
                        confirmed_reconstruction |= nonzero
                    else:
                        confirmed_neuron |= nonzero
                if confirmed_reconstruction and confirmed_neuron:
                    print('Confirmed reconstruction and neuron-geometry gradients to session means.', flush=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite reconstruction objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            count = sum(sizes); total += count
            for name, value in [('reconstruction_loss', reconstruction), ('trial_geometry_loss', trial_geometry),
                                ('neuron_geometry_loss', neuron_geometry)]:
                totals[name] += count*float(value.detach())
        if not smoke and total != sum(len(r['trials']) for r in records.values()):
            raise ValueError('Omitted or repeated trials')
        print(f'Epoch {epoch}: replaying all {sum(len(c) for c in contexts.values())} identity windows', flush=True)
        identity_optimizer.zero_grad(set_to_none=True)
        before = encoder.read_in.weight.detach().clone()
        replay_mean_gradients(encoder, contexts, means, cfg.identity_batch_size, cfg.device, len(work))
        identity_grad = float(torch.nn.utils.clip_grad_norm_(identity_parameters, cfg.optimizer.grad_clip,
                                                           error_if_nonfinite=True))
        if identity_grad <= 0 or encoder.read_in.weight.grad.norm() <= 0:
            raise RuntimeError('No gradient reached nuCLR')
        identity_optimizer.step()
        identity_change = float((encoder.read_in.weight.detach()-before).norm())
        if identity_change <= 0:
            raise RuntimeError('nuCLR parameters did not update')
        means = session_means(encoder, contexts, cfg.identity_batch_size, cfg.device)
        scores = {}
        do_evaluate = not smoke and (epoch == 1 or epoch % cfg.evaluation_every == 0 or epoch == cfg.epochs)
        if do_evaluate:
            identities = {key: F.layer_norm(mean.detach(), (encoder.dim,)) for key, mean in means.items()}
            scores = evaluate(model, records, cfg, output, epoch, make_plots=True, static_identities=identities)
            scores.update(update_neighbors(output, epoch)); evaluated.append(epoch)
        history.append(dict(epoch=epoch, trials=total, steps=len(work), identity_gradient_norm=identity_grad,
            identity_parameter_change=identity_change, epoch_s=time.monotonic()-epoch_start,
            elapsed_s=time.monotonic()-start_time, **{k: v/total for k, v in totals.items()}, **scores))
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            identity_model=encoder.state_dict(), identity_optimizer=identity_optimizer.state_dict(),
            identity_config=identity_config, data_fingerprint=fingerprint,
            config=OmegaConf.to_container(cfg, resolve=True), history=history, smoke=smoke,
            reconstruction_identity_gradient_confirmed=confirmed_reconstruction,
            neuron_geometry_gradient_confirmed=confirmed_neuron,
            torch_rng_state=torch.get_rng_state(), cuda_rng_states=torch.cuda.get_rng_state_all())
        torch.save(saved, output/'checkpoint.tmp'); (output/'checkpoint.tmp').replace(output/'checkpoint.pt')
        if do_evaluate:
            torch.save(saved, output/'ckpt'/f'epoch_{epoch:04d}.pt')
            loss_plot(history, output, title='Fine-tuned NuCLR · shared cross-session reconstruction')
            write_gallery(output, evaluated, records.keys(), title='Fine-tuned NuCLR neuron identities + shared trial reconstruction',
                description='All session windows averaged; reconstruction and both latent geometries train jointly. NuCLR updates once per epoch.',
                diagnostic_note='Familiar-trial fixed-mask diagnostics; full-session neuron context. Reconstruction initialized from scratch; only nuCLR was pretrained.')
            gallery = output/'index.html'
            gallery.write_text(gallery.read_text().replace('Geometry starts after the first warmup epoch.',
                'Both geometry objectives are active from the first fine-tuning epoch.'))
        print(f'Epoch {epoch}/{cfg.epochs}: reconstruction={totals["reconstruction_loss"]/total:.5f}, '
              f'nuCLR gradient={identity_grad:.5f}, update={identity_change:.6f}, seconds={time.monotonic()-epoch_start:.1f}', flush=True)
    if not confirmed_reconstruction or not confirmed_neuron:
        raise RuntimeError('Required identity gradient paths were not confirmed')
    torch.save(dict(model=encoder.state_dict(), config=identity_config, data_fingerprint=fingerprint,
                    fine_tuning_run=str(output), fine_tuning_epochs=epoch), output/'nuclr_finetuned.pt')
    print(f'Completed: {output}', flush=True)
