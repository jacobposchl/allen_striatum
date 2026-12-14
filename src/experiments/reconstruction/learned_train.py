"""Single-recording training with learned static identities and dual geometry."""
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.data.io import require_compute
from src.models.learned_neuron_trial_reconstruction import LearnedNeuronTrialReconstruction
from src.training.pooled_geometry import geometry_losses, masked_error
from src.experiments.reconstruction.pooled_data import load_cached, response_masks, filter_cached_neurons, save_cached
from src.experiments.reconstruction.pooled_evaluate import evaluate, get_batch
from src.experiments.reconstruction.pooled_plots import loss_plot, write_gallery
from src.experiments.reconstruction.pooled_train import batches, restore_training_state
from src.experiments.reconstruction.validation_data import prepare_validation, validation_records
from src.experiments.reconstruction.validation_plots import split_plot, validation_loss_plot


def run(cfg, smoke=False, resume=False):
    require_compute()
    if len(cfg.data.recordings) != 1:
        raise ValueError('Learned identities require exactly one recording per run')
    session = str(cfg.data.recordings[0].date)
    initialization = cfg.get('initialization')
    frozen = initialization is not None and initialization.get('freeze_shared', False)
    if initialization is not None and not frozen:
        raise ValueError('Pretrained initialization currently supports frozen shared parameters only')
    if cfg.epochs < 1 or cfg.batch_size < 3 or not 0 < cfg.masking.fraction < 1:
        raise ValueError('Require positive epochs, >=3 trials per batch, and partial masking')
    if not 0 <= cfg.geometry.warmup_epochs < cfg.epochs:
        raise ValueError('Geometry must be active before the final epoch')
    if cfg.geometry.get('repulsion') is not None:
        repulsion = cfg.geometry.repulsion
        if repulsion.weight < 0 or not 0 < repulsion.margin <= 2 or repulsion.min_harm < 0:
            raise ValueError('Invalid repulsion weight, unit-sphere margin, or minimum substitution harm')
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    output, source = Path(cfg.output), Path(cfg.data_run)
    validation = cfg.get('validation') is not None
    saved = None
    if resume:
        saved = load_checkpoint(output / 'checkpoint.pt')
        if smoke or saved.get('smoke') or cfg.epochs <= saved['epoch']:
            raise ValueError('Resume requires a completed nonsmoke checkpoint and a larger epoch target')
        current = OmegaConf.to_container(cfg, resolve=True)
        for key in set(current) | set(saved['config']):
            if key not in ('epochs', 'method') and current.get(key) != saved['config'].get(key):
                raise ValueError(f'Resume cannot change {key}; only epochs may change')
        if [r['epoch'] for r in saved['history']] != list(range(1, saved['epoch'] + 1)):
            raise ValueError('Incomplete checkpoint history')
        archive = output / f'checkpoint_epoch_{saved["epoch"]:04d}.pt'
        if not archive.exists():
            shutil.copy2(output / 'checkpoint.pt', archive)
        records = load_cached(cfg, output)
    else:
        source_cfg = OmegaConf.load(source / 'config.yaml')
        for key, value in OmegaConf.to_container(cfg.data, resolve=True).items():
            if key != 'recordings' and value != OmegaConf.to_container(source_cfg.data, resolve=True)[key]:
                raise ValueError(f'Cached preprocessing differs for data.{key}')
        records = load_cached(cfg, source)
        output.mkdir(parents=True, exist_ok=False)
        (output / 'cache').mkdir()
        for key, record in records.items():
            directory = output / 'recordings' / key
            shutil.copytree(source / 'recordings' / key, directory)
            shutil.copy2(source / 'cache' / f'{key}.npz', output / 'cache' / f'{key}.npz')
            record['directory'] = directory
            if cfg.get('unit_filter'):
                audit = filter_cached_neurons(record, cfg)
                audit.to_csv(directory / 'neuron_selection.csv', index=False)
                record['units'].to_csv(directory / 'units.csv', index=False)
                save_cached(record, output / 'cache' / f'{key}.npz')
        inventory = pd.read_csv(source / 'recordings.csv')
        for key, record in records.items():
            inventory.loc[inventory.session.eq(key), 'units'] = len(record['units'])
        inventory[inventory.session.isin(records)].to_csv(output / 'recordings.csv', index=False)
    if validation and not resume:
        prepare_validation(cfg, records, output, source)
        split_plot(output)
    cfg.method = dict(
        initialization='Fresh random encoder, decoder, and learned static neuron embeddings. No pretrained weights.',
        static='One learned 128D vector per recorded neuron, layer-normalized and fixed across its trials. No contrastive identity objective or pooled static cache.',
        trial='Shared 64D population trial latent; same masked encoder and decoder structure as the pooled experiment.',
        target='100-ms baseline-relative rate change, normalized by the original fixed per-neuron scale; -0.5 to +3 s response and -2 to -0.5 s baseline.',
        geometry='Detached substitution-harm ranking for both learned neuron identities and shared trial states, each weighted 0.1.',
        evaluation=f'All eligible {session} trials used for training. Fixed-mask diagnostics on familiar trials, not independent generalization.',
        infrequent_group='Neurons in the highest quartile of the fraction of spikes occurring in their most active 10% of trials; zero-spike neurons excluded from this grouping.',
        sampling='Every trial once per epoch; random neuron subsets up to the configured maximum; inverse choice/outcome-frequency reconstruction weighting.')
    if validation:
        cfg.method.update(
            target='100-ms baseline-relative rate change; baseline prior and neuron scale fitted on training trials only. Held-out trial baseline counts remain observed context.',
            evaluation='Distributed held-out trial blocks never enter optimizer updates. Fixed masks; R² references are training-trial means. Best checkpoint selected by validation MSE, so this is validation rather than an untouched test set.',
            infrequent_group='Top quartile of spike concentration in the most active 10% of TRAINING trials; frozen for both splits.',
            sampling='Each training trial once per epoch; training-only condition weights; overlapping raw baseline/response intervals purged from training.')
    if frozen:
        cfg.method.initialization = f'Shared parameters loaded from {initialization.checkpoint} and frozen; fresh learned neuron identities.'
        cfg.method.geometry = 'Both geometry losses retained; gradients update neuron identities only, including their effect on population trial states.'
    if cfg.geometry.get('repulsion') is not None:
        repulsion = cfg.geometry.repulsion
        cfg.method.geometry += (
            f' Explicit repulsion in both spaces: weight {repulsion.weight} within each geometry loss; '
            f'unit-normalized Euclidean separation margin {repulsion.margin}; '
            f'symmetric excess masked normalized MSE must exceed {repulsion.min_harm}. '
            'Teacher harm is detached. Task labels do not define negative pairs.')
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.get('initialization_seed', cfg.seed))
    np.random.seed(cfg.seed)
    torch.set_float32_matmul_precision('high')
    key, record = next(iter(records.items()))
    if smoke and not validation:
        for name in ('counts', 'baseline', 'targets'):
            record[name] = record[name][:12, :48]
        record['scale'] = record['scale'][:48]
        record['events'], record['weights'] = record['events'][:12], record['weights'][:12]
        record['trials'], record['units'] = record['trials'].iloc[:12], record['units'].iloc[:48]
        if 'diagnostic_mask' in record:
            record['diagnostic_mask'] = record['diagnostic_mask'][:12, :48]
    unit_ids = record['units'].id.astype(int).tolist()
    model = LearnedNeuronTrialReconstruction(len(unit_ids), cfg.backbone,
        **OmegaConf.to_container(cfg.model)).to(cfg.device)
    if frozen:
        reference = load_checkpoint(Path(initialization.checkpoint))
        for section in ('backbone', 'model'):
            if OmegaConf.to_container(cfg[section], resolve=True) != reference['config'][section]:
                raise ValueError(f'Pretrained {section} configuration differs')
        shared = {name: value for name, value in reference['model'].items() if name != 'neuron_codes.weight'}
        missing = model.load_state_dict(shared, strict=False)
        if missing.missing_keys != ['neuron_codes.weight'] or missing.unexpected_keys:
            raise ValueError('Pretrained shared parameters do not match the model')
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name == 'neuron_codes.weight')
    if model.backbone.time_bins != record['counts'].shape[-1] or model.response_bins != record['targets'].shape[-1]:
        raise ValueError('Encoder temporal layout does not match the cached responses')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.optimizer.learning_rate,
                                 weight_decay=cfg.optimizer.weight_decay)
    if 'diagnostic_mask' not in record:
        record['diagnostic_mask'] = response_masks(record['targets'].shape, cfg.masking.fraction,
                                                  cfg.masking.block_bins, cfg.seed + 10000)
    trial_split = record['trials'].split.tolist() if validation else None
    if validation:
        subsets = validation_records(record, cfg)
        record, held_record = subsets['train'], subsets['validation']
        records = {key: record}
        for split in ('training', 'validation'):
            (output / split / 'cache').mkdir(parents=True, exist_ok=True)
        for filename in ('loss_curves.png', 'training_history.csv', 'config.yaml', 'recordings.csv'):
            link = output / 'validation' / filename
            if not link.is_symlink():
                link.symlink_to(Path('..') / filename)
        (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8">
<title>December 10 · Distributed trial validation</title>
<style>body{font:16px system-ui;max-width:1300px;margin:30px auto;padding:0 20px}img{width:100%}p{line-height:1.6}</style>
<h1>December 10 · Distributed trial validation</h1>
<p>Fresh learned neuron identities and shared trial latents. Short held-out blocks span the recording.
Baseline priors, scales, reference curves, and infrequent-response groups use training trials only.
The best checkpoint minimizes held-out reconstruction error; these trials are used for model selection.</p>
<p><a href="validation/index.html">Browse held-out reconstructions for every epoch</a> ·
<a href="training_history.csv">Epoch metrics</a> · <a href="trial_split.csv">Trial split</a></p>
<img src="loss_curves.png" alt="Training versus validation error">
<img src="trial_split.png" alt="Validation trials distributed across recording time">'''.replace('December 10', session).replace(
            'Fresh learned neuron identities and shared trial latents.', str(cfg.method.initialization)))
    history, confirmed, first_epoch, elapsed_before = [], set(), 1, 0.
    if resume:
        if saved['unit_ids'] != unit_ids or saved['recording'] != key:
            raise ValueError('Learned embedding identities do not match the prepared recording')
        if validation and saved.get('trial_split') != trial_split:
            raise ValueError('Validation split differs from saved checkpoint')
        restore_training_state(model, optimizer, saved)
        history, confirmed = list(saved['history']), set(saved['geometry_gradient_confirmed'])
        first_epoch, elapsed_before = saved['epoch'] + 1, history[-1]['elapsed_s']
    selection_metric = 'validation_diagnostic_mse' if validation else 'diagnostic_mse'
    best = min((r[selection_metric] for r in history), default=float('inf'))
    title = f'{session} · learned static neuron embeddings + shared trial latents'
    start, final_epoch = time.monotonic(), 1 if smoke else int(cfg.epochs)
    print(f'{len(unit_ids)} neurons, {len(record["trials"])} trials; '
          f'{"resumed" if resume else "frozen shared model" if frozen else "fresh random initialization"}; no identity contrastive loss', flush=True)
    for epoch in range(first_epoch, final_epoch + 1):
        hidden_all = response_masks(record['targets'].shape, cfg.masking.fraction,
                                    cfg.masking.block_bins, cfg.seed + epoch * 100)
        rng = np.random.default_rng(cfg.seed + epoch)
        work = batches(records, cfg.batch_size, rng)
        if smoke:
            work = work[:1]
        sums = dict(total_loss=0., reconstruction_loss=0., trial_geometry_loss=0., neuron_geometry_loss=0.)
        if cfg.geometry.get('repulsion') is not None:
            for space in ('trial', 'neuron'):
                for metric in ('ranking_loss', 'repulsion_loss', 'repulsion_pairs', 'repulsion_active_pairs'):
                    sums[f'{space}_geometry_{metric}'] = 0.
        total, active = 0, smoke or epoch > cfg.geometry.warmup_epochs
        model.train()
        if frozen:
            model.eval()  # Keep the frozen shared mapping deterministic; gradients still reach identities.
        for step, (_, rows) in enumerate(work):
            neurons = torch.from_numpy(np.sort(rng.choice(len(unit_ids), min(cfg.max_units_per_batch, len(unit_ids)), replace=False)))
            values = get_batch(record, rows, cfg.device, neurons)
            hidden = hidden_all[rows][:, neurons].to(cfg.device)
            targets = record['targets'][rows][:, neurons].to(cfg.device)
            weights = record['weights'][rows].to(cfg.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                prediction, identities, states = model(*values, hidden, neurons.to(cfg.device), cfg.data.bin_size_s)
                reconstruction = masked_error(prediction, targets, hidden, weights)
                trial = neuron = reconstruction.new_zeros(())
                if active:
                    chosen = torch.as_tensor(rng.choice(len(neurons), min(cfg.geometry.neurons_per_batch, len(neurons)), replace=False), device=cfg.device)
                    trial, neuron, ts, ns, _, _ = geometry_losses(model, identities, states, targets,
                        hidden, chosen, weights, cfg.geometry)
                    if cfg.geometry.get('repulsion') is not None:
                        for space, stats in [('trial', ts), ('neuron', ns)]:
                            for metric in ('ranking_loss', 'repulsion_loss', 'repulsion_pairs', 'repulsion_active_pairs'):
                                sums[f'{space}_geometry_{metric}'] += len(rows) * stats[f'geometry_{metric}']
                    trial_parameter = model.neuron_codes.weight if frozen else model.state_head[2].weight
                    for name, loss, parameter, stats in [('trial', trial, trial_parameter, ts),
                                                        ('neuron', neuron, model.neuron_codes.weight, ns)]:
                        if name not in confirmed and (stats['geometry_triplets'] or stats.get('geometry_repulsion_active_pairs', 0)):
                            gradient = torch.autograd.grad(loss, parameter, retain_graph=True)[0]
                            if gradient.norm().item() > 0:
                                confirmed.add(name)
                                print(f'Confirmed {name} geometry gradient: {gradient.norm().item():.5g}', flush=True)
                loss = reconstruction + cfg.geometry.trial_weight * trial + cfg.geometry.neuron_weight * neuron
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for name, value in [('total_loss', loss), ('reconstruction_loss', reconstruction),
                                ('trial_geometry_loss', trial), ('neuron_geometry_loss', neuron)]:
                sums[name] += len(rows) * float(value.detach())
            total += len(rows)
        with torch.no_grad():
            identities = {key: model.static_codes(torch.arange(len(unit_ids), device=cfg.device))}
        scores = evaluate(model, records, cfg, output / 'training' if validation else output, epoch,
                          make_plots=not smoke and not validation, static_identities=identities)
        if validation:
            held_scores = evaluate(model, {key: held_record}, cfg, output / 'validation', epoch,
                                   make_plots=not smoke, static_identities=identities)
            scores.update({'validation_' + name: value for name, value in held_scores.items()})
        row = dict(epoch=epoch, trials=total, elapsed_s=elapsed_before + time.monotonic() - start,
                   geometry_active=active, **{name: value / total for name, value in sums.items()}, **scores)
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training_history.csv', index=False)
        if validation:
            validation_loss_plot(history, output, session=session)
            write_gallery(output / 'validation', range(1, epoch + 1), records.keys(),
                title=f'{session} · Held-out trial reconstructions',
                description=f'Distributed held-out blocks · {"frozen shared model" if frozen else "fresh initialization"} · learned neuron parameters · both reconstruction-aware geometry objectives.',
                diagnostic_note='Held-out trials never enter optimizer updates. Normalization and R² references use training trials only. Validation selects the best checkpoint.')
        else:
            loss_plot(history, output, title=title)
            write_gallery(output, range(1, epoch + 1), records.keys(), title=title,
                description=f'{session} only · learned neuron parameters · no identity contrastive loss · all eligible trials used for training.')
        saved = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            config=OmegaConf.to_container(cfg, resolve=True), history=history, recording=key,
            unit_ids=unit_ids, smoke=smoke, geometry_gradient_confirmed=sorted(confirmed),
            torch_rng_state=torch.get_rng_state(),
            cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        if validation:
            saved['trial_split'] = trial_split
        temporary = output / 'checkpoint.tmp'
        torch.save(saved, temporary)
        temporary.replace(output / 'checkpoint.pt')
        if scores[selection_metric] < best:
            best = scores[selection_metric]
            shutil.copy2(output / 'checkpoint.pt', output / 'checkpoint_best.pt')
        print(f'EPOCH_COMPLETE {epoch}/{cfg.epochs}: reconstruction={row["reconstruction_loss"]:.4f}; '
              f'diagnostic MSE={scores["diagnostic_mse"]:.4f}; '
              + (f'validation MSE={scores[selection_metric]:.4f}; ' if validation else '')
              + f'elapsed={row["elapsed_s"]:.0f}s', flush=True)
    if not smoke and confirmed != {'trial', 'neuron'}:
        raise RuntimeError('Both geometry objectives must demonstrate nonzero gradients')
    if smoke and confirmed != {'trial', 'neuron'}:
        print('Fresh smoke model has not yet produced usable comparisons for: ' +
              ', '.join(sorted({'trial', 'neuron'} - confirmed)) +
              '. Full training must confirm both geometry gradients.', flush=True)
    print(f'COMPLETED {final_epoch} epochs: {output}', flush=True)
    return output
