"""Noise-adjusted trial-shape variability without imposing response clusters."""
import hashlib
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.dunl_interleaved_search import fingerprint
from src.experiments.responses.dunl_search_fit import prepare_data
from src.experiments.responses.dunl_shape_states import infer, normalize_shapes
from src.experiments.responses.dunl_shape_flexibility import shape_variability
from src.models.dunl_response import load_reference, make_model


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    source, output, cache = map(resolve, [cfg.source, cfg.output, cfg.cache])
    saved = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Source filters differ from shared eligibility')
    original = OmegaConf.load(resolve(saved.visualization.source)/'config.yaml')
    original_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(original).items() if k != 'resolved'})
    if fingerprint(original_cfg, original.resolved.source_config) != saved.resolved.fingerprint:
        raise ValueError('Data or original model code changed since fitting')
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    source_cfg = saved.resolved.source_config
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    sessions, units, _, edges = collect_trials(source_cfg)
    np.testing.assert_array_equal(units.global_unit_id, pd.read_csv(source/'units.csv').global_unit_id)
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Source units fail shared eligibility')
    splits = pd.read_csv(source/'trial_splits.csv')
    for session in sessions:
        recording = session['units'].recording_file.iloc[0]
        selected = splits[splits.recording_file == recording].set_index('source_trial_row').loc[session['trials'].source_trial_row]
        np.testing.assert_allclose(selected.go_cue_s, session['trials'].goCue_start_time)
        session['split'] = selected.split.to_numpy()
    fitted = torch.load(source/'model.pt', map_location='cpu', weights_only=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = prepare_data(sessions, ['test'], fitted['background'], device)
    counts = data['counts'][:, 0].cpu().numpy().astype(np.int64)
    unit = data['unit']
    with np.load(resolve(cfg.reconstructions)) as reconstructed:
        if str(reconstructed['model_sha256']) != model_hash:
            raise ValueError('Reconstruction cache belongs to a different model')
        np.testing.assert_array_equal(reconstructed['unit_index'], unit)
        np.testing.assert_array_equal(reconstructed['source_trial_row'], data['trial'])
        rates, times = reconstructed['rates'], reconstructed['times']
    meta = pd.read_csv(source/'group_distributions'/'test_trial_annotations.csv')
    np.testing.assert_array_equal(meta.unit_index, unit)
    np.testing.assert_array_equal(meta.source_trial_row, data['trial'])
    totals = counts.sum(axis=1)
    shapes, norm = normalize_shapes(rates)
    valid = (totals > 0) & (norm > 1e-7)
    # This ranking measures dispersion across the session, not adjacent-trial switching.
    empty_pairs = (np.array([], int), np.array([], int))
    observed = shape_variability(shapes, valid, unit, empty_pairs, len(units))[:, [0, 2, 3]]
    rows = data['rows']
    probabilities = np.maximum(gaussian_filter1d(np.stack([counts[r].mean(axis=0) for r in rows]),
        cfg.null_smoothing_bins, axis=1), 1e-12)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    spec = fitted['spec']
    model_cfg = OmegaConf.merge(saved, {'unrolling_steps': spec['steps']})
    reference = load_reference(resolve(saved.reference_root)/'model.py', saved.reference_sha256)
    model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], model_cfg, device)
    model.load_state_dict(fitted['state_dict'])
    model.eval()
    key = hashlib.sha256((model_hash+str(cfg.seed)+str(cfg.null_smoothing_bins)+
        'multinomial-fixed-shape-v1').encode()).hexdigest()
    null = []
    started = time.monotonic()
    print(f'Ranking {len(units)} neurons; fixed-shape controls: {cfg.noise_repeats} repeats.', flush=True)
    for repeat in range(cfg.noise_repeats):
        path = cache/f'noise_{repeat:03d}.npz'
        if path.exists():
            with np.load(path) as cached:
                if str(cached['fingerprint']) != key:
                    raise ValueError('Noise control cache does not match model or settings')
                result = cached['variability']
        else:
            began = time.monotonic()
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, repeat]))
            simulated = np.empty_like(counts)
            for index, r in enumerate(rows):
                simulated[r] = rng.multinomial(totals[r], probabilities[index])
            np.testing.assert_array_equal(simulated.sum(axis=1), totals)
            predicted = infer(model, simulated, unit, data['background'], cfg.batch_size)
            normalized, simulated_norm = normalize_shapes(predicted)
            result = shape_variability(normalized, (totals > 0) & (simulated_norm > 1e-7),
                unit, empty_pairs, len(units))[:, [0, 2, 3]]
            np.savez_compressed(path, variability=result, fingerprint=key)
            if repeat == 0 or (repeat+1) % 4 == 0:
                print(f'Noise controls {repeat+1}/{cfg.noise_repeats}; last repeat {time.monotonic()-began:.1f}s.', flush=True)
        null.append(result)
    null = np.stack(null)
    table = units.copy()
    table['test_trials'] = [len(r) for r in rows]
    table['shape_trials'] = [int(valid[r].sum()) for r in rows]
    table['mean_rate_hz'] = [counts[r].mean()/source_cfg.bin_size_s for r in rows]
    table['shape_variability'] = observed[:, 0]
    table['noise_variability'] = np.nanmean(null[:, :, 0], axis=0)
    table['excess_variability'] = observed[:, 0]-table.noise_variability
    table['noise_sd'] = np.nanstd(null[:, :, 0], axis=0, ddof=1)
    table['noise_mean_mc_se'] = table.noise_sd/np.sqrt(cfg.noise_repeats)
    for half in range(2):
        table[f'half_{half+1}_excess'] = observed[:, half+1]-np.nanmean(null[:, :, half+1], axis=0)
    eligible = table.shape_trials >= cfg.minimum_shape_trials
    table['variability_rank'] = table.excess_variability.where(eligible).rank(ascending=False, method='first')
    ranked = table[eligible].sort_values('variability_rank')
    table.sort_values('variability_rank', na_position='last').to_csv(output/'ranked_neurons.csv', index=False)
    meta['shape_defined'] = valid
    meta['spike_count'] = totals
    meta.to_csv(output/'test_trials.csv', index=False)
    top_ids = ranked.head(6).unit_index.to_numpy()
    stable_ids = ranked.sort_values('shape_variability').head(3).unit_index.to_numpy()
    from src.experiments.responses.dunl_selected8_flexibility_plot import draw
    draw(table, meta, counts, rates, shapes, times, top_ids, stable_ids, output)
    cfg.resolved = dict(model_sha256=model_hash, source_fingerprint=saved.resolved.fingerprint,
        bin_size_s=float(source_cfg.bin_size_s), window_s=list(source_cfg.window_s),
        normalization='Subtract trial temporal mean and divide by L2 norm; zero-spike and flat trials have undefined shape',
        ranking='Mean pairwise correlation distance of test reconstructions minus mean fixed-shape noise-control distance',
        null='Fixed per-neuron test mean PSTH smoothed 100 ms; multinomial spikes preserve every observed trial total; frozen-model reconstruction; 32 repeats',
        eligibility='Shared unit filters unchanged; variability ranking additionally requires 20 defined-shape test trials',
        interpretation='Exploratory neuron ranking, not per-neuron significance; includes timing shifts, gradual drift, and condition differences; does not establish switching between discrete states',
        units=len(units), rankable_units=len(ranked), test_neuron_trials=len(meta),
        undefined_shape_trials=int((~valid).sum()), median_excess=float(ranked.excess_variability.median()),
        positive_excess_units=int((ranked.excess_variability > 0).sum()),
        half_rank_correlation=float(spearmanr(ranked.half_1_excess, ranked.half_2_excess).statistic),
        top_example_units=top_ids.tolist(), stable_example_units=stable_ids.tolist(),
        elapsed_seconds=time.monotonic()-started)
    OmegaConf.save(cfg, output/'config.yaml')
    print(ranked.head(12)[['unit_index', 'label', 'ccf_acronym', 'animal', 'shape_trials',
        'shape_variability', 'noise_variability', 'excess_variability', 'mean_rate_hz']].to_string(index=False), flush=True)
    print(OmegaConf.to_yaml(cfg.resolved), flush=True)
