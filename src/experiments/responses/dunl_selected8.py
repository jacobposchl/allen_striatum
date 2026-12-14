"""Final eight-kernel refit using the completed search's partition and epoch choice."""
import hashlib

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.shared_temporal_factors import fit_basis, time_masks
from src.experiments.responses.dunl_interleaved_search import background_rates, fingerprint
from src.experiments.responses.dunl_search_fit import cpu_state, fit_candidate, prepare_data, save_checkpoint
from src.experiments.responses.dunl_responses import score
from src.experiments.responses.dunl_kernel_occupancy import infer_usage
from src.experiments.responses.dunl_shape_states import normalize_shapes
from src.models.dunl_response import load_reference, predict


def response_shapes(model, data, units, times, cfg, output, cache):
    """Embed balanced held-out reconstructed shapes; metadata never enters fitting."""
    from umap import UMAP

    model_hash = hashlib.sha256((output/'model.pt').read_bytes()).hexdigest()
    path = cache/'test_reconstructions.npz'
    if path.exists():
        with np.load(path) as saved:
            if str(saved['model_sha256']) != model_hash:
                raise ValueError('Reconstruction cache belongs to a different model')
            np.testing.assert_array_equal(saved['unit_index'], data['unit'])
            np.testing.assert_array_equal(saved['source_trial_row'], data['trial'])
            rates = saved['rates']
    else:
        rates = np.empty((len(data['unit']), len(times)), np.float32)
        model.eval()
        with torch.no_grad():
            for start in range(0, len(rates), cfg.batch_size):
                stop = min(start+cfg.batch_size, len(rates))
                y = data['counts'][start:stop]
                log_rate, _ = predict(model, y, torch.ones_like(y),
                    data['background'][data['unit'][start:stop]])
                rates[start:stop] = log_rate.exp().cpu().numpy()[:, 0]/float(times[1]-times[0])
        np.savez_compressed(path, rates=rates, unit_index=data['unit'],
            source_trial_row=data['trial'], times=times, model_sha256=model_hash)
    normalized, norm = normalize_shapes(rates)
    nonzero = data['counts'].sum(dim=(1, 2)).cpu().numpy() > 0
    valid = (norm > 1e-7) & nonzero
    rng = np.random.default_rng(cfg.seed)
    selected = []
    for rows in data['rows']:
        eligible = rows[valid[rows]]
        selected.extend(rng.choice(eligible, min(len(eligible), cfg.shape_trials_per_unit), replace=False))
    selected = np.asarray(selected, dtype=int)
    features = normalized[selected]
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1., atol=1e-5)
    table = pd.DataFrame(dict(cache_row=selected, unit_index=data['unit'][selected],
                              source_trial_row=data['trial'][selected]))
    table = table.merge(units[['unit_index', 'global_unit_id', 'animal', 'recording_file',
                               'label', 'ccf_acronym']], on='unit_index', validate='many_to_one')
    # RMS-normalized curves provide a readable common scale in the response atlas.
    curves = features*np.sqrt(len(times))
    contrast = curves[:, (times >= 0) & (times < 1)].mean(axis=1)
    contrast -= curves[:, (times >= 2) & (times < 5)].mean(axis=1)
    table['early_minus_late'] = contrast
    print(f'Embedding {len(table):,} held-out trial shapes from {table.unit_index.nunique()} neurons.', flush=True)
    coordinates = UMAP(n_neighbors=cfg.umap_neighbors, min_dist=cfg.umap_min_dist,
        n_epochs=cfg.umap_epochs, metric='euclidean', random_state=cfg.seed,
        n_jobs=1).fit_transform(features)
    principal = PCA(n_components=2, random_state=cfg.seed)
    pcs = principal.fit_transform(features)
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite UMAP coordinates')
    table['umap_1'], table['umap_2'] = coordinates.T
    table['pc1'], table['pc2'] = pcs.T
    table.to_csv(output/'trial_shape_coordinates.csv', index=False)
    from src.experiments.responses.dunl_selected8_plot import draw_shapes
    draw_shapes(table, curves, times, principal.explained_variance_ratio_, output)
    return dict(model_sha256=model_hash, test_neuron_trials=len(rates), plotted_neuron_trials=len(table),
        plotted_neurons=int(table.unit_index.nunique()), excluded_zero_or_flat_trials=int((~valid).sum()),
        features='Full reconstructed rate curve, subtract temporal mean, divide by L2 norm; no time warping',
        selection='Up to 20 nonzero, nonflat held-out trials per neuron, seed 42; no biological labels in fitting',
        interpretation='Descriptive geometry of reconstructed responses; UMAP gaps and directions are not cluster tests',
        pca_variance_fraction=principal.explained_variance_ratio_.tolist())


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('The selected-model refit requires CUDA')
    source, output, cache = map(resolve, [cfg.source, cfg.output, cfg.cache])
    saved = OmegaConf.load(source/'config.yaml')
    source_cfg = saved.resolved.source_config
    filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != filters:
        raise ValueError('Search cohort differs from shared unit filters')
    fit_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(saved).items() if k != 'resolved'})
    if fingerprint(fit_cfg, source_cfg) != saved.resolved.fingerprint:
        raise ValueError('Search code, data, or configuration changed since selection')
    spec = OmegaConf.to_container(cfg.model)
    candidates = pd.read_csv(source/'search_results.csv')
    for field, value in spec.items():
        candidates = candidates[candidates[field] == value]
    if len(candidates) != 1:
        raise ValueError('Selected configuration must identify one completed search fit')
    epochs = int(candidates.iloc[0].best_epoch)
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if (output/'config.yaml').exists():
        previous = OmegaConf.load(output/'config.yaml')
        if previous.resolved.fingerprint != saved.resolved.fingerprint or dict(previous.resolved.selected) != spec:
            raise ValueError('Output belongs to a different model or data source')
    sessions, units, _, edges = collect_trials(source_cfg)
    np.testing.assert_array_equal(units.global_unit_id, pd.read_csv(source/'units.csv').global_unit_id)
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Model cohort fails shared eligibility filters')
    splits = pd.read_csv(source/'trial_splits.csv')
    for session in sessions:
        recording = session['units'].recording_file.iloc[0]
        local = splits[splits.recording_file == recording].set_index('source_trial_row')
        local = local.loc[session['trials'].source_trial_row]
        np.testing.assert_allclose(local.go_cue_s, session['trials'].goCue_start_time)
        session['split'] = local.split.to_numpy()
    units.to_csv(output/'units.csv', index=False)
    splits.to_csv(output/'trial_splits.csv', index=False)
    resolved = OmegaConf.to_container(saved.resolved)
    resolved.update(selected=spec, selected_epochs=epochs,
        selection='User-selected eight-kernel configuration from the validation performance plateau; seed 0 epoch selected on validation',
        final_refit='Train+validation at seed 0 for the validation-selected 35 epochs; original interleaved test partition retained',
        interpretation='Descriptive analysis after the search; test set was previously inspected for the 16-kernel model')
    resolved.pop('elapsed_run_seconds', None)
    validation_summary = pd.read_csv(source/'validation_summary.csv')
    for field, value in spec.items():
        if field != 'seed':
            validation_summary = validation_summary[validation_summary[field] == value]
    resolved['selected_validation_mse'] = float(validation_summary.iloc[0].validation_mse)
    config = OmegaConf.merge(fit_cfg, {'output': str(output), 'cache': str(cache),
        'resolved': resolved, 'visualization': OmegaConf.to_container(cfg)})
    OmegaConf.save(config, output/'config.yaml')
    background = background_rates(sessions, ['train', 'validation'])
    combined = prepare_data(sessions, ['train', 'validation'], background, 'cuda')
    masks = time_masks(len(edges)-1, source_cfg)
    reference = load_reference(resolve(saved.reference_root)/'model.py', saved.reference_sha256)
    print(f'Refitting {spec} for {epochs} epochs on train+validation.', flush=True)
    model, fitted = fit_candidate(reference, spec, combined, None, None, masks, fit_cfg, cache, fixed_epochs=epochs)
    del combined
    torch.cuda.empty_cache()
    save_checkpoint(dict(spec=spec, state_dict=cpu_state(model), background=background,
        unit_ids=units.global_unit_id.to_list(), bin_size_s=source_cfg.bin_size_s), output/'model.pt')
    pd.DataFrame(fitted['history']).to_csv(output/'learning_curve.csv', index=False)
    kernels = model.H.detach().cpu().numpy()[:, 0]
    pd.DataFrame(kernels.T, columns=[f'kernel_{i+1}' for i in range(len(kernels))],
        index=pd.Index(np.arange(kernels.shape[1])*source_cfg.bin_size_s, name='lag_s')).to_csv(output/'kernels.csv')
    data = prepare_data(sessions, ['test'], background, 'cuda')
    final_basis = fit_basis(sessions, source_cfg, allowed=('train', 'validation'))
    eval_cfg = OmegaConf.merge(fit_cfg, {'unrolling_steps': spec['steps']})
    test = score(model, data, final_basis['scales']*source_cfg.bin_size_s, masks, eval_cfg)
    test.merge(units[['unit_index', 'global_unit_id', 'animal', 'label', 'ccf_acronym']],
        on='unit_index', validate='one_to_one').to_csv(output/'test_unit_scores.csv', index=False)
    reference_scores = pd.read_csv(source/'test_summary.csv')
    reference_scores = reference_scores[reference_scores.method.isin(['constant', 'unit_psth', 'psth_residual_smoothing'])].copy()
    psth = reference_scores.loc[reference_scores.method == 'unit_psth', 'mse'].iloc[0]
    reference_scores = pd.concat([reference_scores, pd.DataFrame([dict(method='DUNL 8 kernels',
        mse=test.mse.mean(), gain_over_psth_pct=100*(1-test.mse.mean()/psth), evaluation='hidden-bin prediction')])])
    reference_scores.to_csv(output/'test_summary.csv', index=False)
    print(reference_scores.to_string(index=False), flush=True)
    summary, usage, shares, audit = infer_usage(model, data, units, cfg, source_cfg.bin_size_s)
    np.testing.assert_allclose(shares.sum(axis=1), 1., atol=1e-6)
    summary.to_csv(output/'neuron_summary.csv', index=False)
    usage.to_csv(output/'unit_kernel_usage.csv', index=False)
    from src.experiments.responses.dunl_selected8_plot import draw_kernels_usage
    draw_kernels_usage(kernels, source_cfg.bin_size_s, summary, shares, output)
    print('Saved kernels and neuron usage figures.', flush=True)
    resolved['occupancy'] = dict(audit, usage='Trial RMS of additive log-rate contribution, averaged across test trials, normalized within neuron',
        median_dominant_share=float(summary.dominant_share.median()),
        median_effective_kernels=float(summary.effective_kernels.median()))
    resolved['response_shapes'] = response_shapes(model, data, units, (edges[:-1]+edges[1:])/2, cfg, output, cache)
    config.resolved = resolved
    OmegaConf.save(config, output/'config.yaml')
    print(f'Complete: {output}', flush=True)
