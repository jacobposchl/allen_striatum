"""Train fresh reconstruction with global cross-session donors and full-session nuCLR updates."""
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
from src.experiments.reconstruction.global_neighbors import refresh_trial_bank, neighbor_step
from src.experiments.reconstruction.pooled_data import prepare, response_masks
from src.experiments.reconstruction.pooled_evaluate import evaluate
from src.experiments.reconstruction.pooled_plots import loss_plot, write_gallery
from src.experiments.reconstruction.frozen_neighbors import update_neighbors
from src.experiments.reconstruction.finetune_identities import prepare_contexts, session_means, replay_mean_gradients


def run(cfg, smoke=False):
    require_compute()
    if cfg.epochs < 1 or cfg.evaluation_every < 1 or cfg.steps_per_epoch < 1:
        raise ValueError('Invalid epoch or step settings')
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
        optimization='Trial encoder/decoder update each randomly selected uniform-session anchor batch, including live cross-session donors and their own reconstruction. NuCLR is fixed within an epoch; accumulate raw-mean gradients, replay every context window, then take one nuCLR AdamW step on the mean minibatch gradient. Dropout disabled for identity means and replay; trial encoder retains 25% dropout.',
        geometry='Direct masked reconstruction with two nearest candidates from distinct other sessions plus one random candidate from a third session. Detached softmax weights favor lower donor reconstruction errors. Conditioning codes are detached for each swap; donor codes and shared decoder receive gradients. Trial bank is search-only and refreshed each epoch and at sampled rows; donors are re-encoded live.',
        initialization='Fresh randomly initialized shared trial encoder and decoder, seeded independently after loading nuCLR. Both AdamW optimizers start empty. Only nuCLR uses pretrained weights, from the original 10-epoch CP/ACB checkpoint.',
        evaluation='Same 1016 CP/ACB neurons, 4726 fitted trials, and fixed diagnostic masks. Evaluate after updated identity means are recomputed; cosine 15-neighbor label agreement every five epochs. Not held-out generalization.')
    cfg.method.trial_pooling = ('Identity-gated mean of activity features.' if cfg.model.get('identity_conditioned_pooling', True) else
        'Unweighted mean of activity features; no neuron-embedding input or gradient path to trial latents. Existing baseline, masks and bout inputs retained. Neuron identities still condition the decoder and receive reconstruction/neuron-donor gradients.')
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
    history, evaluated, sampling_history = [], [], []
    start_time = time.monotonic()
    confirmed_reconstruction = confirmed_neuron = confirmed_trial = False
    if not smoke:
        torch.save(dict(epoch=0, model=model.state_dict(), optimizer=optimizer.state_dict(),
            identity_model=encoder.state_dict(), identity_optimizer=identity_optimizer.state_dict(),
            config=OmegaConf.to_container(cfg, resolve=True), smoke=False), output/'ckpt'/'epoch_0000.pt')
        identities = {key: F.layer_norm(mean.detach(), (encoder.dim,)) for key, mean in means.items()}
        scores = evaluate(model, records, cfg, output, 0, make_plots=False, static_identities=identities)
        scores.update(update_neighbors(output, 0))
        history.append(dict(epoch=0, reconstruction_loss=np.nan, trial_neighbor_loss=np.nan,
                            neuron_neighbor_loss=np.nan, elapsed_s=time.monotonic()-start_time, **scores))
    for epoch in range(1, (1 if smoke else cfg.epochs)+1):
        epoch_start = time.monotonic()
        model.train()
        rng = np.random.default_rng(cfg.seed+epoch)
        masks = {key: response_masks(r['targets'].shape, cfg.masking.fraction,
            cfg.masking.block_bins, cfg.seed+100*epoch+i)
            for i, (key, r) in enumerate(records.items())}
        bank, trial_refs = refresh_trial_bank(model, records, means, cfg)
        bank_lookup = {ref: i for i, ref in enumerate(trial_refs)}
        steps = 2 if smoke else cfg.steps_per_epoch
        totals = dict(reconstruction_loss=0., trial_neighbor_loss=0., neuron_neighbor_loss=0., total_loss=0.)
        statistic_totals = {}
        anchor_counts = {key: np.zeros(len(r['trials']), dtype=int) for key, r in records.items()}
        keys = list(records)
        for step_index in range(steps):
            key = str(rng.choice(keys))
            rows = torch.as_tensor(rng.choice(len(records[key]['trials']), cfg.batch_size, replace=False))
            anchor_counts[key][rows.numpy()] += 1
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                reconstruction, neuron_loss, trial_loss, encoded, stats, donor_outputs = neighbor_step(
                    model, records, means, masks, bank, trial_refs, key, rows, cfg, rng)
                loss = reconstruction + cfg.neighbors.neuron_weight*neuron_loss + cfg.neighbors.trial_weight*trial_loss
            if not (confirmed_reconstruction and confirmed_neuron and confirmed_trial):
                gradients = torch.autograd.grad(reconstruction, list(means.values()), retain_graph=True, allow_unused=True)
                confirmed_reconstruction |= sum(float(g.norm()) for g in gradients if g is not None) > 0
                gradient = torch.autograd.grad(neuron_loss, donor_outputs[0], retain_graph=True)[0]
                confirmed_neuron |= float(gradient.norm()) > 0
                gradient = torch.autograd.grad(trial_loss, donor_outputs[1], retain_graph=True)[0]
                confirmed_trial |= float(gradient.norm()) > 0
                if confirmed_reconstruction and confirmed_neuron and confirmed_trial:
                    print('Confirmed own-reconstruction and both live-donor gradient paths.', flush=True)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite global-neighbor objective')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            # Cache is never a training target: subsequent retrievals re-encode selected donors.
            with torch.no_grad():
                for session, (encoded_rows, states) in encoded.items():
                    indices = [bank_lookup[session, int(row)] for row in encoded_rows]
                    bank[indices] = states.detach().float()
            for name, value in [('reconstruction_loss', reconstruction), ('trial_neighbor_loss', trial_loss),
                                ('neuron_neighbor_loss', neuron_loss), ('total_loss', loss)]:
                totals[name] += float(value.detach())
            for name, value in stats.items():
                statistic_totals[name] = statistic_totals.get(name, 0.)+value
        total = sum(int(counts.sum()) for counts in anchor_counts.values())
        for session, counts in anchor_counts.items():
            sampling_history.append(dict(epoch=epoch, session=session, anchor_draws=int(counts.sum()),
                unique_anchor_trials=int((counts > 0).sum()), available_trials=len(counts)))
        pd.DataFrame(sampling_history).to_csv(output/'sampling_history.csv', index=False)
        print(f'Epoch {epoch}: replaying all {sum(len(c) for c in contexts.values())} identity windows', flush=True)
        identity_optimizer.zero_grad(set_to_none=True)
        before = encoder.read_in.weight.detach().clone()
        replay_mean_gradients(encoder, contexts, means, cfg.identity_batch_size, cfg.device, steps)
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
        history.append(dict(epoch=epoch, anchor_trials=total, steps=steps, identity_gradient_norm=identity_grad,
            identity_parameter_change=identity_change, epoch_s=time.monotonic()-epoch_start,
            elapsed_s=time.monotonic()-start_time, **{k: v/steps for k, v in totals.items()},
            **{k: v/steps for k, v in statistic_totals.items()}, **scores))
        pd.DataFrame(history).to_csv(output/'training_history.csv', index=False)
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            identity_model=encoder.state_dict(), identity_optimizer=identity_optimizer.state_dict(),
            identity_config=identity_config, data_fingerprint=fingerprint,
            config=OmegaConf.to_container(cfg, resolve=True), history=history, smoke=smoke,
            reconstruction_identity_gradient_confirmed=confirmed_reconstruction,
            neuron_donor_gradient_confirmed=confirmed_neuron, trial_donor_gradient_confirmed=confirmed_trial,
            torch_rng_state=torch.get_rng_state(), cuda_rng_states=torch.cuda.get_rng_state_all())
        torch.save(saved, output/'checkpoint.tmp'); (output/'checkpoint.tmp').replace(output/'checkpoint.pt')
        if do_evaluate:
            torch.save(saved, output/'ckpt'/f'epoch_{epoch:04d}.pt')
            loss_plot(history, output, title='Global cross-session neighbors · fresh reconstruction + fine-tuned NuCLR')
            write_gallery(output, evaluated, records.keys(), title='Global cross-session donor reconstruction',
                description=cfg.method.trial_pooling+' Fresh shared reconstruction; two nearby and one random donor from distinct other sessions directly reconstruct anchor activity. Own activity is also reconstructed. NuCLR updates once per epoch through all session windows.',
                diagnostic_note='Familiar-trial fixed-mask diagnostics; full-session neuron context. Reconstruction initialized from scratch; only nuCLR was pretrained.')
            gallery = output/'index.html'
            gallery.write_text(gallery.read_text().replace('Geometry starts after the first warmup epoch.',
                'Direct neuron and trial donor reconstruction losses are active from the first epoch.'))
        print(f'Epoch {epoch}/{cfg.epochs}: reconstruction={totals["reconstruction_loss"]/steps:.5f}, '
              f'nuCLR gradient={identity_grad:.5f}, update={identity_change:.6f}, seconds={time.monotonic()-epoch_start:.1f}', flush=True)
    if not (confirmed_reconstruction and confirmed_neuron and confirmed_trial):
        raise RuntimeError('Required identity gradient paths were not confirmed')
    torch.save(dict(model=encoder.state_dict(), config=identity_config, data_fingerprint=fingerprint,
                    fine_tuning_run=str(output), fine_tuning_epochs=epoch), output/'nuclr_finetuned.pt')
    print(f'Completed: {output}', flush=True)
