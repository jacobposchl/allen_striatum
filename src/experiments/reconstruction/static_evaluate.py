"""Assess static neuron codes, population reliance, and reconstruction fidelity."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

from src.models.population_forecast import poisson_nll
from src.training.population_geometry import swap_ranking_loss
from src.training.local_reconstruction_geometry import static_code_swap_harm, local_ranking_loss
from src.experiments.reconstruction.quality import unit_metrics, summarize_units


@torch.inference_mode()
def evaluate(cfg, records, unit_indices, model, output, history):
    model.eval()
    state_tables, score_rows, unit_tables, geometry_rows, neuron_geometry, state_diagnostics = [], [], [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    for key, record in records.items():
        counts = torch.as_tensor(record['counts'].astype(np.float32), device=cfg.device)
        identity = record['identities'].to(cfg.device)
        indices = unit_indices[key].to(cfg.device)
        codes = model.neuron_codes(indices)
        states, responses, rates = [], [], []
        for start in range(0, len(counts), cfg.batch_size):
            target = counts[start:start + cfg.batch_size]
            identities = identity[None].expand(len(target), -1, -1)
            ids = indices[None].expand(len(target), -1)
            mask = torch.ones(target.shape[:2], dtype=torch.bool, device=cfg.device)
            state, response, prediction = model(target, identities, ids, mask)
            states.append(state)
            responses.append(response)
            rates.append(prediction.cpu().numpy())
        states, responses = torch.cat(states), torch.cat(responses)
        rates = np.concatenate(rates)
        state_tables.append(states.cpu().numpy())
        centered = states.cpu().numpy().astype(float)
        centered -= centered.mean(0)
        components, singular, _ = np.linalg.svd(centered, full_matrices=False)
        variance = singular ** 2 / (singular ** 2).sum()
        population_rate = record['counts'].astype(float).mean((1, 2)) / cfg.bin_size_s
        state_diagnostics.append(dict(recording_id=key, population_pc1_variance=float(variance[0]),
                                      population_first3_variance=float(variance[:3].sum()),
                                      pc1_abs_correlation_population_rate=float(abs(np.corrcoef(components[:, 0] * singular[0], population_rate)[0, 1]))))
        np.save(output / 'recordings' / key / 'response_latents.npy', responses.cpu().numpy())
        np.save(output / 'cache' / f'{key}_reconstructed_counts.npy', rates)
        references = {}
        for name, directory in [('original_population_only', cfg.data_run), ('activity_code', cfg.activity_code_run)]:
            directory = Path(directory)
            source_units = pd.read_csv(directory / 'recordings' / key / 'units.csv')
            source_trials = pd.read_csv(directory / 'recordings' / key / 'trials.csv')
            if source_units.source_unit_row.to_list() != record['units'].source_unit_row.to_list():
                raise ValueError(f'Reference unit order differs: {directory}, {key}')
            if source_trials.stored_trial_index.to_list() != record['trials'].stored_trial_index.to_list():
                raise ValueError(f'Reference trial order differs: {directory}, {key}')
            references[name] = np.load(directory / 'cache' / f'{key}_reconstructed_counts.npy')
            if references[name].shape != rates.shape:
                raise ValueError(f'Reference reconstruction shape differs: {directory}, {key}')
        donor = torch.roll(torch.arange(len(counts), device=cfg.device), len(counts) // 2)
        code_donor = torch.roll(torch.arange(len(identity), device=cfg.device), len(identity) // 2)
        average_state = states.mean(0)
        # Evaluate a constant input once; different GEMM batch shapes can otherwise
        # introduce tiny numerical differences that create spurious correlations.
        mean_prediction = model.decode(identity, codes, average_state[None].expand(len(identity), -1))
        mean_codes = codes.mean(0)[None].expand_as(codes)
        psth = counts.mean(0).clamp_min(1e-6)
        constant = counts.mean((0, 2))[:, None].clamp_min(1e-6)
        controls = dict(population_mean=[], codes_mean=[], gain_codes_mean=[])
        rows = []
        for start in range(0, len(counts), cfg.batch_size):
            stop = min(start + cfg.batch_size, len(counts))
            sl = slice(start, stop)
            identities = identity[None].expand(stop - start, -1, -1)
            static_codes = codes[None].expand(stop - start, -1, -1)
            average_codes = mean_codes[None].expand_as(static_codes)
            own = states[sl, None].expand(-1, len(identity), -1)
            altered_response = model.condition_response(identities, average_codes, own)
            variants = dict(
                full=torch.as_tensor(rates[sl], device=cfg.device),
                population_mean=mean_prediction[None].expand_as(counts[sl]),
                population_swapped=model.decode(identities, static_codes, states[donor[sl], None].expand_as(own)),
                codes_mean=model.decode(identities, average_codes, own),
                codes_swapped=model.decode(identities, codes[code_donor][None].expand_as(static_codes), own),
                gain_codes_mean=model.decode_response(identities, static_codes, altered_response),
                unit_psth=psth.expand_as(counts[sl]), unit_mean=constant.expand_as(counts[sl]),
                **{name: torch.as_tensor(value[sl], device=cfg.device) for name, value in references.items()})
            for name in controls:
                controls[name].append(variants[name].cpu().numpy())
            nll = {name: poisson_nll(value, counts[sl]).mean((1, 2)).cpu().numpy() for name, value in variants.items()}
            for offset, trial in enumerate(range(start, stop)):
                row = dict(recording_id=key, trial_row=trial,
                           stored_trial_index=int(record['trials'].stored_trial_index.iloc[trial]), donor_trial_row=int(donor[trial]))
                row.update({name + '_nll': float(value[offset]) for name, value in nll.items()})
                rows.append(row)
        score_rows.extend(rows)
        variants = dict(full=rates, **references, **{name: np.concatenate(values) for name, values in controls.items()})
        for name, prediction in variants.items():
            unit = unit_metrics(record['counts'], prediction, cfg.bin_size_s)
            unit['recording_id'], unit['variant'] = key, name
            unit['unit_row'] = np.arange(len(identity))
            unit['unit_id'] = record['units'].id.to_numpy()
            unit['region'] = record['units'].ccf_acronym.to_numpy()
            unit['sorting'] = record['units'].decoder_label.to_numpy()
            unit_tables.append(unit)
        chosen = np.sort(rng.choice(len(counts), min(cfg.evaluation.geometry_trials_per_session, len(counts)), replace=False))
        e = identity[None].expand(len(chosen), -1, -1)
        c = codes[None].expand(len(chosen), -1, -1)
        pop_harm, response_harm = static_code_swap_harm(model, e, c, states[chosen], counts[chosen], cfg.geometry.chunk_size)
        _, pop_stats = swap_ranking_loss(states[chosen], pop_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
        _, response_stats = local_ranking_loss(responses[chosen], response_harm, cfg.geometry.margin, cfg.geometry.min_harm_gap)
        d = (torch.cdist(states[chosen], states[chosen]) / np.sqrt(cfg.model.state_dim)).cpu().numpy()
        u = responses[chosen].transpose(0, 1)
        ud = (torch.cdist(u, u) / np.sqrt(cfg.model.response_dim)).cpu().numpy()
        h, uh = pop_harm.cpu().numpy(), response_harm.cpu().numpy()
        upper = np.triu_indices(len(chosen), 1)
        correlations = []
        for i in range(len(identity)):
            rho = float(spearmanr(ud[i][upper], uh[i][upper]).statistic) if min(ud[i][upper].std(), uh[i][upper].std()) > 1e-12 else np.nan
            correlations.append(rho)
            neuron_geometry.append(dict(recording_id=key, unit_id=int(record['units'].id.iloc[i]), response_distance_harm_spearman=rho))
        geometry_rows.append(dict(recording_id=key, sampled_trials=len(chosen), population_triplets=pop_stats['geometry_triplets'],
                                  response_triplets=response_stats['geometry_triplets'],
                                  population_rank=pop_stats['geometry_ranking_accuracy'] if pop_stats['geometry_triplets'] else np.nan,
                                  response_rank=response_stats['geometry_ranking_accuracy'] if response_stats['geometry_triplets'] else np.nan,
                                  population_distance_harm_spearman=float(spearmanr(d[upper], h[upper]).statistic),
                                  response_distance_harm_spearman_median=float(np.nanmedian(correlations))))
        np.savez_compressed(output / 'cache' / f'{key}_geometry.npz', trial_rows=chosen,
                            population_distance=d, population_harm=h, response_distance=ud, response_harm=uh)
        mean_scores = pd.DataFrame(rows).mean(numeric_only=True)
        print(f'Evaluation {key[7:17]}: full NLL={mean_scores.full_nll:.4f}; population mean={mean_scores.population_mean_nll:.4f}; '
              f'population swapped={mean_scores.population_swapped_nll:.4f}; old population={mean_scores.original_population_only_nll:.4f}', flush=True)
    np.save(output / 'dynamic_latents.npy', np.concatenate(state_tables))
    scores = pd.DataFrame(score_rows)
    scores.to_csv(output / 'reconstruction_scores.csv', index=False)
    ablations = scores.groupby('recording_id')[[name for name in scores if name.endswith('_nll')]].mean()
    ablations.to_csv(output / 'ablation_summary.csv')
    unit_table = pd.concat(unit_tables, ignore_index=True)
    unit_table.to_csv(output / 'unit_metrics.csv', index=False)
    summary = summarize_units(unit_table)
    summary.to_csv(output / 'reconstruction_summary.csv', index=False)
    pd.DataFrame(geometry_rows).to_csv(output / 'geometry_summary.csv', index=False)
    pd.DataFrame(neuron_geometry).to_csv(output / 'neuron_geometry.csv', index=False)
    pd.DataFrame(state_diagnostics).to_csv(output / 'population_state_diagnostics.csv', index=False)
    from src.experiments.reconstruction.static_plots import plot
    plot(cfg, records, output, history, summary, ablations, unit_table)
