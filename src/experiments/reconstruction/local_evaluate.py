"""Save representations, reconstruction comparisons, and pathway substitution controls."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.models.population_forecast import poisson_nll
from src.training.population_geometry import swap_ranking_loss
from src.training.local_reconstruction_geometry import population_swap_harm, local_swap_harm, local_ranking_loss
from src.experiments.reconstruction.quality import unit_metrics, summarize_units


@torch.inference_mode()
def evaluate(cfg, records, model, output, history):
    model.eval()
    all_states, scores, unit_tables, geometry_rows, neuron_geometry = [], [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    source = Path(cfg.data_run)
    for key, record in records.items():
        counts = torch.as_tensor(record['counts'].astype(np.float32), device=cfg.device)
        identity = record['identities'].to(cfg.device)
        states, local_codes, features, rates = [], [], [], []
        for start in range(0, len(counts), cfg.batch_size):
            target = counts[start:start + cfg.batch_size]
            identities = identity[None].expand(len(target), -1, -1)
            mask = torch.ones(target.shape[:2], device=cfg.device, dtype=torch.bool)
            state, local, prediction, feature = model(target, identities, mask)
            states.append(state)
            local_codes.append(local)
            features.append(feature)
            rates.append(prediction.cpu().numpy())
        states, local_codes, features = torch.cat(states), torch.cat(local_codes), torch.cat(features)
        rates = np.concatenate(rates)
        all_states.append(states.cpu().numpy())
        np.save(output / 'recordings' / key / 'local_latents.npy', local_codes.cpu().numpy())
        np.save(output / 'cache' / f'{key}_reconstructed_counts.npy', rates)
        donor_indices = torch.roll(torch.arange(len(counts), device=cfg.device), len(counts) // 2)
        mean_state, mean_local = states.mean(0), local_codes.mean(0)
        psth = counts.mean(0).clamp_min(1e-6)
        constant = counts.mean((0, 2))[:, None].clamp_min(1e-6)
        previous = np.load(source / 'cache' / f'{key}_reconstructed_counts.npy')
        if previous.shape != rates.shape:
            raise ValueError(f'Baseline reconstruction dimensions do not match: {key}')
        corrected = dict(population_mean=[], local_mean=[])
        session_scores = []
        for start in range(0, len(counts), cfg.batch_size):
            stop = min(start + cfg.batch_size, len(counts))
            ids = slice(start, stop)
            donor = donor_indices[ids]
            identities = identity[None].expand(stop - start, -1, -1)
            own_state = states[ids, None].expand(-1, len(identity), -1)
            shifted_state = states[donor, None].expand(-1, len(identity), -1)
            average_state = mean_state[None, None].expand_as(own_state)
            own_local = local_codes[ids]
            shifted_local = model.condition_local(features[ids], identities, shifted_state)
            average_conditioned_local = model.condition_local(features[ids], identities, average_state)
            variants = dict(
                full=torch.as_tensor(rates[ids], device=cfg.device),
                population_swapped_direct=model.decode(identities, shifted_state, own_local),
                population_swapped=model.decode(identities, shifted_state, shifted_local),
                population_mean=model.decode(identities, average_state, average_conditioned_local),
                local_swapped=model.decode(identities, own_state, local_codes[donor]),
                local_mean=model.decode(identities, own_state, mean_local[None].expand_as(own_local)),
                both_swapped=model.decode(identities, shifted_state, local_codes[donor]),
                unit_psth=psth.expand_as(counts[ids]),
                unit_mean=constant.expand_as(counts[ids]),
                previous_population_only=torch.as_tensor(previous[ids], device=cfg.device))
            for name in corrected:
                corrected[name].append(variants[name].cpu().numpy())
            nll = {name: poisson_nll(value, counts[ids]).mean((1, 2)).cpu().numpy() for name, value in variants.items()}
            for offset, trial in enumerate(range(start, stop)):
                row = dict(recording_id=key, trial_row=trial,
                           stored_trial_index=int(record['trials'].stored_trial_index.iloc[trial]),
                           donor_trial_row=int(donor[offset]))
                row.update({name + '_nll': float(value[offset]) for name, value in nll.items()})
                session_scores.append(row)
        scores.extend(session_scores)
        variants = dict(full=rates, previous_population_only=previous,
                        **{name: np.concatenate(value) for name, value in corrected.items()})
        for name, value in variants.items():
            unit = unit_metrics(record['counts'], value, cfg.bin_size_s)
            unit['recording_id'], unit['variant'] = key, name
            unit['unit_row'] = np.arange(len(identity))
            unit['unit_id'] = record['units'].id.to_numpy()
            unit['region'] = record['units'].ccf_acronym.to_numpy()
            unit['sorting'] = record['units'].decoder_label.to_numpy()
            unit_tables.append(unit)
        chosen = np.sort(rng.choice(len(counts), min(cfg.evaluation.geometry_trials_per_session, len(counts)), replace=False))
        selected_identity = identity[None].expand(len(chosen), -1, -1)
        population_harm = population_swap_harm(model, selected_identity, states[chosen], features[chosen], counts[chosen], cfg.geometry.chunk_size)
        neuron_harm = local_swap_harm(model, selected_identity, states[chosen], local_codes[chosen], counts[chosen], cfg.geometry.chunk_size)
        _, population_stats = swap_ranking_loss(states[chosen], population_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
        _, neuron_stats = local_ranking_loss(local_codes[chosen], neuron_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
        distance = torch.cdist(states[chosen], states[chosen]) / np.sqrt(cfg.model.state_dim)
        local = local_codes[chosen].transpose(0, 1)
        local_distance = torch.cdist(local, local) / np.sqrt(cfg.model.local_dim)
        d, h = distance.cpu().numpy(), population_harm.cpu().numpy()
        ld, lh = local_distance.cpu().numpy(), neuron_harm.cpu().numpy()
        upper = np.triu_indices(len(chosen), 1)
        correlations = []
        for unit_index in range(len(identity)):
            values, harms = ld[unit_index][upper], lh[unit_index][upper]
            rho = float(spearmanr(values, harms).statistic) if min(values.std(), harms.std()) > 1e-12 else np.nan
            correlations.append(rho)
            neuron_geometry.append(dict(recording_id=key, unit_id=int(record['units'].id.iloc[unit_index]),
                                        local_distance_harm_spearman=rho))
        geometry_rows.append(dict(recording_id=key, sampled_trials=len(chosen),
                                  population_triplets=population_stats['geometry_triplets'],
                                  local_triplets=neuron_stats['geometry_triplets'],
                                  population_ranking_accuracy=(population_stats['geometry_ranking_accuracy']
                                                               if population_stats['geometry_triplets'] else np.nan),
                                  local_ranking_accuracy=(neuron_stats['geometry_ranking_accuracy']
                                                          if neuron_stats['geometry_triplets'] else np.nan),
                                  population_distance_harm_spearman=float(spearmanr(d[upper], h[upper]).statistic),
                                  local_distance_harm_spearman_median=float(np.nanmedian(correlations))))
        np.savez_compressed(output / 'cache' / f'{key}_geometry.npz', trial_rows=chosen,
                            population_distance=d, population_harm=h, local_distance=ld, local_harm=lh)
        summary = pd.DataFrame(session_scores).mean(numeric_only=True)
        print(f'Evaluation {key[7:17]}: full NLL={summary.full_nll:.4f}; '
              f'population mean={summary.population_mean_nll:.4f}; local mean={summary.local_mean_nll:.4f}; '
              f'previous={summary.previous_population_only_nll:.4f}', flush=True)
    np.save(output / 'dynamic_latents.npy', np.concatenate(all_states))
    scores = pd.DataFrame(scores)
    scores.to_csv(output / 'reconstruction_scores.csv', index=False)
    ablations = scores.groupby('recording_id')[[c for c in scores if c.endswith('_nll')]].mean()
    ablations.to_csv(output / 'ablation_summary.csv')
    unit_table = pd.concat(unit_tables, ignore_index=True)
    unit_table.to_csv(output / 'unit_metrics.csv', index=False)
    summary = summarize_units(unit_table)
    summary.to_csv(output / 'reconstruction_summary.csv', index=False)
    pd.DataFrame(geometry_rows).to_csv(output / 'geometry_summary.csv', index=False)
    pd.DataFrame(neuron_geometry).to_csv(output / 'neuron_geometry.csv', index=False)
    from src.experiments.reconstruction.local_plots import plot
    plot(cfg, records, output, history, summary, ablations, unit_table)
