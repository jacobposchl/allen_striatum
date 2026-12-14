"""Fit static per-neuron response codes and state-dependent response geometry."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.experiments.reconstruction.data import load_prepared_run
from src.experiments.reconstruction.local_train import session_batches
from src.models.static_neuron_reconstruction import StaticNeuronReconstruction
from src.models.population_forecast import poisson_nll
from src.training.population_geometry import swap_ranking_loss
from src.training.local_reconstruction_geometry import static_code_swap_harm, local_ranking_loss


def run(cfg):
    require_compute()
    if cfg.epochs < 1 or cfg.batch_size < 3 or cfg.cpu_threads < 1:
        raise ValueError('Positive epochs/threads and batch size >=3 are required')
    if not 0 <= cfg.geometry.warmup_epochs < cfg.epochs:
        raise ValueError('Geometry must be active for at least one epoch')
    if min(cfg.geometry.population_weight, cfg.geometry.response_weight, cfg.geometry.margin) <= 0:
        raise ValueError('Both geometry weights and margin must be positive')
    if cfg.geometry.min_harm_gap < 0 or cfg.geometry.chunk_size < 1:
        raise ValueError('Invalid geometry gap or chunk size')
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'cache').mkdir()
    torch.set_num_threads(cfg.cpu_threads)
    records, data_hash = load_prepared_run(cfg, output)
    fixed_identities = {key: record['identities'].clone() for key, record in records.items()}
    identity_device = {key: value.to(cfg.device) for key, value in fixed_identities.items()}
    unit_indices, mappings, offset = {}, [], 0
    for key, record in records.items():
        size = len(record['units'])
        unit_indices[key] = torch.arange(offset, offset + size, dtype=torch.long)
        mappings.append(pd.DataFrame(dict(recording_id=key, unit_row=np.arange(size),
                                          unit_id=record['units'].id.to_numpy(), code_index=np.arange(offset, offset + size))))
        offset += size
    pd.concat(mappings, ignore_index=True).to_csv(output / 'neuron_code_index.csv', index=False)
    cfg.model.num_units = offset
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = StaticNeuronReconstruction(**OmegaConf.to_container(cfg.model)).to(cfg.device)
    initial_codes = model.neuron_codes.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.learning_rate, weight_decay=cfg.optimizer.weight_decay)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    total_trials = sum(len(record['counts']) for record in records.values())
    resolved.update(data_checkpoint_sha256=data_hash, trials=total_trials, units=offset,
                    neuron_code_definition='One learned vector per recorded neuron, shared across all trials. It is optimized with reconstruction and response geometry; pretrained NuCLR identities remain frozen.',
                    response_definition='u(i,t) = [1 + gain(identity_i, code_i)] * features(population_state_t). Baseline(identity,code) + response_decoder(u) yields expected counts through softplus.',
                    information_path='Population state is the only trial-varying decoder input. No local activity encoder, trial lookup, or skip connection. Neuron codes are not passed to the population encoder.',
                    geometry_definition='Detached same-neuron population-state substitution costs. Mean harm shapes population geometry; per-neuron harm shapes derived response coordinates, not the static codes directly.',
                    batching='Same-session batches shuffled across four sessions; every trial used once per epoch.',
                    reconstruction_definition='Complete observed cue +/-1 s; 20-ms counts; all eligible trials fitted. No masking or hidden-activity prediction claim.')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    history, gradients = [], {}
    start = time.monotonic()
    print(f'Training {total_trials} trials / {len(records)} sessions / {offset} neurons; one learned {cfg.model.code_dim}D code per neuron', flush=True)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batches = session_batches(records, cfg.batch_size, np.random.default_rng(cfg.seed + epoch))
        totals = dict(loss=0., reconstruction_nll=0., population_loss=0., response_loss=0.)
        triplets, correct = dict(population=0, response=0), dict(population=0., response=0.)
        active = epoch > cfg.geometry.warmup_epochs
        for key, ids in batches:
            counts = torch.as_tensor(records[key]['counts'][ids].astype(np.float32), device=cfg.device)
            identities = identity_device[key][None].expand(len(ids), -1, -1)
            indices = unit_indices[key].to(cfg.device)[None].expand(len(ids), -1)
            mask = torch.ones(counts.shape[:2], dtype=torch.bool, device=cfg.device)
            optimizer.zero_grad(set_to_none=True)
            states, responses, rates = model(counts, identities, indices, mask)
            reconstruction = poisson_nll(rates, counts).mean()
            population_loss = response_loss = reconstruction.new_zeros(())
            if active:
                codes = model.neuron_codes(indices)
                population_harm, response_harm = static_code_swap_harm(model, identities, codes, states, counts, cfg.geometry.chunk_size)
                population_loss, population_stats = swap_ranking_loss(states, population_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                response_loss, response_stats = local_ranking_loss(responses, response_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
                for name, loss_value, stats, parameter in [
                    ('population', population_loss, population_stats, model.state_encoder[1].weight),
                    ('response', response_loss, response_stats, model.neuron_gain.weight),
                ]:
                    triplets[name] += stats['geometry_triplets']
                    correct[name] += stats['geometry_ranking_accuracy'] * stats['geometry_triplets']
                    if name not in gradients and stats['geometry_triplets']:
                        grad = torch.autograd.grad(loss_value, parameter, retain_graph=True)[0]
                        if grad.norm().item() > 0:
                            gradients[name] = dict(epoch=epoch, norm=grad.norm().item())
                            print(f'Confirmed {name} geometry gradient: {grad.norm().item():.5g}', flush=True)
            loss = reconstruction + cfg.geometry.population_weight * population_loss + cfg.geometry.response_weight * response_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optimizer.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            for name, value in [('loss', loss), ('reconstruction_nll', reconstruction),
                                ('population_loss', population_loss), ('response_loss', response_loss)]:
                totals[name] += len(ids) * value.item()
        row = dict(epoch=epoch, steps=len(batches), trials=total_trials, geometry_active=active,
                   elapsed_s=time.monotonic() - start, code_change_norm=float((model.neuron_codes.weight.detach() - initial_codes).norm(dim=-1).mean()),
                   **{name: value / total_trials for name, value in totals.items()})
        for name in triplets:
            row[name + '_triplets'] = triplets[name]
            row[name + '_ranking_accuracy'] = correct[name] / triplets[name] if triplets[name] else np.nan
        history.append(row)
        pd.DataFrame(history).to_csv(output / 'training.csv', index=False)
        for key in records:
            if not torch.equal(identity_device[key].cpu(), fixed_identities[key]):
                raise RuntimeError('Frozen NuCLR identities changed')
        checkpoint = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(), config=resolved,
                          identities=fixed_identities, unit_indices=unit_indices, geometry_gradients=gradients,
                          recordings={key: dict(source_identity=r['source_identity'], source_unit_rows=r['units'].source_unit_row.to_list())
                                      for key, r in records.items()})
        torch.save(checkpoint, output / 'checkpoint.tmp')
        (output / 'checkpoint.tmp').replace(output / 'checkpoint.pt')
        print(f'Epoch {epoch:2d}/{cfg.epochs}: NLL={row["reconstruction_nll"]:.4f}; '
              f'population rank={row["population_ranking_accuracy"]:.3f}; response rank={row["response_ranking_accuracy"]:.3f}; '
              f'elapsed={row["elapsed_s"]:.0f}s', flush=True)
    if set(gradients) != {'population', 'response'}:
        raise RuntimeError('Geometry objectives did not both produce a verified encoder gradient')
    np.save(output / 'neuron_codes.npy', model.neuron_codes.weight.detach().cpu().numpy())
    from src.experiments.reconstruction.static_evaluate import evaluate
    evaluate(cfg, records, unit_indices, model, output, pd.DataFrame(history))
    print(f'Completed {cfg.epochs}-epoch static-code experiment: {output}', flush=True)
