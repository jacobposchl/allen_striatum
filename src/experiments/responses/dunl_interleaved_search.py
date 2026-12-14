"""Interleaved trial-block selection of DUNL size, sparsity, and inference depth."""
import hashlib
from itertools import product
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.shared_temporal_factors import fit_basis, time_masks
from src.experiments.responses.temporal_factor_evaluation import masked_scores
from src.experiments.responses.dunl_responses import score
from src.experiments.responses.dunl_search_fit import candidate_name, cpu_state, fit_candidate, prepare_data, save_checkpoint
from src.models.dunl_response import load_reference


def interleaved_split(cues, support, block_size, seed):
    """Balance each five-block neighborhood, then purge absolute-time overlap."""
    cues = np.asarray(cues)
    if len(cues) < 5*block_size or np.any(np.diff(cues) <= 0):
        raise ValueError('Need at least five ordered trial blocks')
    rng = np.random.default_rng(seed)
    blocks = np.arange(len(cues))//block_size
    names = np.array(['train', 'validation', 'test'])
    probabilities = np.array([.6, .2, .2])
    labels = []
    for start in range(0, blocks[-1]+1, 5):
        size = min(5, blocks[-1]+1-start)
        if size == 5:
            local = np.array([0, 0, 0, 1, 2])
        else:
            existing = np.bincount(labels, minlength=3)
            local = []
            for _ in range(size):
                deficit = probabilities*(existing.sum()+1)-existing
                selected = int(np.argmax(deficit+rng.uniform(0, 1e-8, 3)))
                local.append(selected)
                existing[selected] += 1
        labels.extend(rng.permutation(local))
    assigned = names[np.asarray(labels)[blocks]]
    split = assigned.copy()
    changes = np.flatnonzero(assigned[1:] != assigned[:-1])+1
    for i in changes:
        boundary = (cues[i-1]+cues[i])/2
        split[(cues+support[0] < boundary) & (cues+support[1] > boundary)] = 'purged'
    if min(np.sum(split == name) for name in names) < 3:
        raise ValueError('Too few trials remain after interleaved boundary purging')
    return split, assigned, blocks


def set_splits(sessions, cfg, source_cfg):
    support = [min(source_cfg.window_s[0], source_cfg.baseline_window_s[0]),
               max(source_cfg.window_s[1], source_cfg.baseline_window_s[1])]
    records, audit = [], []
    for i, session in enumerate(sessions):
        trials, units = session['trials'], session['units']
        split, assigned, blocks = interleaved_split(trials.goCue_start_time, support,
                                                    cfg.trial_block_size, cfg.split_seed+i)
        session['split'] = split
        recording = units.recording_file.iloc[0]
        records.append(pd.DataFrame(dict(recording_file=recording,
            source_trial_row=trials.source_trial_row, go_cue_s=trials.goCue_start_time,
            block=blocks, assigned_split=assigned, split=split)))
        audit.append(dict(recording_file=recording, units=len(units), trials=len(trials),
                          **{name: int(np.sum(split == name)) for name in
                             ['train', 'validation', 'test', 'purged']}))
    return pd.concat(records, ignore_index=True), pd.DataFrame(audit)


def background_rates(sessions, allowed):
    return np.concatenate([gaussian_filter1d(s['counts'][:, np.isin(s['split'], allowed)].mean(axis=1),
                                            2., axis=-1) for s in sessions])


def baseline_candidates(cfg):
    candidates = {}
    for sigma in cfg.smoothing_sigma_s:
        candidates[f'smoothing_{sigma:g}'] = dict(kind='smoothing', sigma_s=float(sigma))
        for strength in cfg.residual_smoothing_strengths:
            candidates[f'residual_{sigma:g}_{strength:g}'] = dict(kind='residual', sigma_s=float(sigma),
                                                               strength=float(strength))
    return candidates


def select_baselines(sessions, source_cfg, cfg, initial, output):
    candidates = baseline_candidates(cfg)
    validation, _ = masked_scores(sessions, initial, 0, 0., source_cfg, candidates, 'validation')
    summary = validation.groupby('method', as_index=False).mse.mean()
    summary.to_csv(output/'baseline_validation.csv', index=False)
    selected = {}
    for family, prefix in [('smoothing', 'smoothing_'), ('psth_residual_smoothing', 'residual_')]:
        name = summary[summary.method.str.startswith(prefix)].sort_values('mse').iloc[0].method
        selected[family] = candidates[name]
    print('Validation-selected baselines:', selected, flush=True)
    return selected


def fingerprint(cfg, source_cfg):
    digest = hashlib.sha256((OmegaConf.to_yaml(cfg)+OmegaConf.to_yaml(source_cfg)).encode())
    root = Path(__file__).resolve().parents[3]
    for name in ['src/experiments/responses/dunl_interleaved_search.py',
                 'src/experiments/responses/dunl_search_fit.py',
                 'src/experiments/responses/shared_temporal_data.py',
                 'src/experiments/responses/shared_temporal_factors.py',
                 'src/experiments/responses/temporal_factor_evaluation.py',
                 'src/experiments/responses/dunl_responses.py',
                 'src/models/dunl_response.py']:
        digest.update((root/name).read_bytes())
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        digest.update(f'{path}:{path.stat().st_size}:{path.stat().st_mtime_ns}'.encode())
    return digest.hexdigest()


def summarize_candidates(results):
    keys = ['kernels', 'length', 'sparsity', 'steps']
    return results.groupby(keys, as_index=False).agg(validation_mse=('validation_mse', 'mean'),
        seed_sd=('validation_mse', 'std'), seeds=('seed', 'nunique'),
        selected_epoch=('best_epoch', 'median'))


def run(cfg, prepare_only=False):
    require_compute()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('This search requires the available CUDA GPU')
    if list(cfg.seeds) != [0, 1, 2]:
        raise ValueError('The declared search uses fixed seeds 0, 1, 2')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    cfg.unit_filters = load_unit_filters()
    source_cfg = OmegaConf.load(resolve(cfg.source)/'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters) != cfg.unit_filters:
        raise ValueError('Historical cohort filters do not match current filters')
    source_cfg.recording_root = cfg.recording_root
    source_cfg.unit_filters = cfg.unit_filters
    key = fingerprint(cfg, source_cfg)
    cache = resolve(cfg.cache)/key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    existing = output/'config.yaml'
    if existing.exists() and OmegaConf.load(existing).resolved.fingerprint != key:
        raise ValueError('Output already contains a different search; choose another output path')
    sessions, units, _, edges = collect_trials(source_cfg)
    original = pd.read_csv(resolve(cfg.source)/'units.csv')
    np.testing.assert_array_equal(units.global_unit_id.astype(str), original.global_unit_id.astype(str))
    splits, audit = set_splits(sessions, cfg, source_cfg)
    splits.to_csv(output/'trial_splits.csv', index=False)
    audit.to_csv(output/'session_support.csv', index=False)
    units.to_csv(output/'units.csv', index=False)
    resolved = dict(fingerprint=key, cache=str(cache), source_config=OmegaConf.to_container(source_cfg),
        split='20-trial blocks; 3/1/1 allocation within each five-block neighborhood; overlap purged',
        checkpoint_validation='Fixed time-spaced validation trials per unit; final ranking on all validation trials',
        selection='Screen at seed 0; repeat four kernel-count finalists at seeds 1/2; deepen two finalists; minimum mean validation MSE',
        final_refit='Prespecified seed 0, selected seed-0 epoch; train+validation; test evaluated only after selection',
        interpretation='Interleaved reconstruction evaluation; this dataset has previously been examined',
        mask='250-ms targets with 100-ms guards; identical deterministic validation/test masks across candidates')
    saved_cfg = OmegaConf.merge(cfg, {'resolved': resolved})
    OmegaConf.save(saved_cfg, output/'config.yaml')
    print('Interleaved cohort:', len(units), 'units', audit[['train', 'validation', 'test', 'purged']].sum().to_dict(), flush=True)
    if prepare_only:
        return
    started = time.monotonic()
    masks = time_masks(len(edges)-1, source_cfg)
    initial = fit_basis(sessions, source_cfg)
    initial_scales = initial['scales']*source_cfg.bin_size_s
    selected_baselines = select_baselines(sessions, source_cfg, cfg, initial, output)
    background = background_rates(sessions, ['train'])
    training = prepare_data(sessions, ['train'], background, 'cuda')
    validation = prepare_data(sessions, ['validation'], background, 'cuda')
    subset = prepare_data(sessions, ['validation'], background, 'cuda', cfg.validation_trials_per_unit)
    reference = load_reference(resolve(cfg.reference_root)/'model.py', cfg.reference_sha256)
    results = []

    def evaluate(spec, stage):
        model, fitted = fit_candidate(reference, spec, training, subset, initial_scales, masks, cfg, cache)
        fit_cfg = OmegaConf.merge(cfg, {'unrolling_steps': spec['steps']})
        path = cache/(candidate_name(spec)+'_validation.csv')
        if path.exists():
            scores = pd.read_csv(path)
        else:
            scores = score(model, validation, initial_scales, masks, fit_cfg)
            scores.to_csv(path, index=False)
        row = dict(**spec, stage=stage, validation_mse=float(scores.mse.mean()),
                   best_epoch=fitted['best_epoch'], epochs=fitted['epoch'],
                   training_seconds=fitted['elapsed'], converged=fitted['converged'])
        results.append(row)
        table = pd.DataFrame(results)
        table.to_csv(output/'search_results.csv', index=False)
        summarize_candidates(table).to_csv(output/'validation_summary.csv', index=False)
        pd.DataFrame(fitted['history']).to_csv(cache/(candidate_name(spec)+'_history.csv'), index=False)
        print(f"Stage {stage}: {candidate_name(spec)} full validation {row['validation_mse']:.6f} "
              f"({len(results)} fits complete)", flush=True)
        del model
        torch.cuda.empty_cache()
        return row

    for kernels, duration, sparsity in product(cfg.kernel_counts, cfg.kernel_duration_s, cfg.sparsity):
        evaluate(dict(kernels=int(kernels), length=round(duration/source_cfg.bin_size_s),
                      sparsity=float(sparsity), seed=0, steps=int(cfg.screen_unrolling_steps)), 1)
    screen = pd.DataFrame(results).sort_values('validation_mse')
    finalists = screen.drop_duplicates('kernels').head(cfg.seed_finalists)
    finalists.to_csv(output/'seed_finalists.csv', index=False)
    print('Stage 2 finalists:', finalists[['kernels', 'length', 'sparsity']].to_dict('records'), flush=True)
    for row in finalists.itertuples():
        for seed in list(cfg.seeds)[1:]:
            evaluate(dict(kernels=int(row.kernels), length=int(row.length), sparsity=float(row.sparsity),
                          seed=int(seed), steps=int(cfg.screen_unrolling_steps)), 2)
    groups = summarize_candidates(pd.DataFrame(results))
    deeper = groups[groups.seeds == len(cfg.seeds)].sort_values('validation_mse').head(cfg.inference_finalists)
    deeper.to_csv(output/'inference_finalists.csv', index=False)
    print('Stage 3 finalists:', deeper[['kernels', 'length', 'sparsity']].to_dict('records'), flush=True)
    for row in deeper.itertuples():
        for steps, seed in product(cfg.finalist_unrolling_steps, cfg.seeds):
            evaluate(dict(kernels=int(row.kernels), length=int(row.length), sparsity=float(row.sparsity),
                          seed=int(seed), steps=int(steps)), 3)
    groups = summarize_candidates(pd.DataFrame(results))
    selected = groups[groups.seeds == len(cfg.seeds)].sort_values(['validation_mse', 'kernels', 'steps']).iloc[0]
    spec = dict(kernels=int(selected.kernels), length=int(selected.length), sparsity=float(selected.sparsity),
                steps=int(selected.steps), seed=0)
    seed_zero = pd.DataFrame(results)
    for name, value in spec.items():
        seed_zero = seed_zero[seed_zero[name] == value]
    epochs = int(seed_zero.iloc[0].best_epoch)
    resolved.update(selected=spec, selected_epochs=epochs, selected_validation_mse=float(selected.validation_mse),
                    selected_baselines=selected_baselines, search_fits=len(results))
    OmegaConf.save(OmegaConf.merge(cfg, {'resolved': resolved}), output/'config.yaml')
    del training, validation, subset
    torch.cuda.empty_cache()
    final_basis = fit_basis(sessions, source_cfg, allowed=('train', 'validation'))
    background = background_rates(sessions, ['train', 'validation'])
    combined = prepare_data(sessions, ['train', 'validation'], background, 'cuda')
    model, fitted = fit_candidate(reference, spec, combined, None, None, masks, cfg, cache, fixed_epochs=epochs)
    del combined
    torch.cuda.empty_cache()
    test_data = prepare_data(sessions, ['test'], background, 'cuda')
    final_cfg = OmegaConf.merge(cfg, {'unrolling_steps': spec['steps']})
    scales = final_basis['scales']*source_cfg.bin_size_s
    tests, _ = masked_scores(sessions, final_basis, 0, 0., source_cfg, selected_baselines, 'test')
    tests = tests[tests.method != 'factors']
    for name, full, background_only in [('DUNL', False, False), ('DUNL background', False, True),
                                         ('DUNL full reconstruction', True, False)]:
        values = score(model, test_data, scales, masks, final_cfg, full=full, background_only=background_only)
        values['method'] = name
        tests = pd.concat([tests, values], ignore_index=True)
    tests = tests.merge(units[['unit_index', 'global_unit_id', 'animal', 'recording_file', 'label', 'ccf_acronym']],
                        on='unit_index', validate='many_to_one')
    tests.to_csv(output/'test_unit_scores.csv', index=False)
    summary = tests.groupby('method', as_index=False).mse.mean()
    baseline_mse = float(summary.loc[summary.method == 'unit_psth', 'mse'].iloc[0])
    summary['gain_over_psth_pct'] = 100*(1-summary.mse/baseline_mse)
    summary['evaluation'] = np.where(summary.method == 'DUNL full reconstruction',
                                     'all-bin reconstruction', 'hidden-bin prediction')
    summary.loc[summary.evaluation == 'all-bin reconstruction', 'gain_over_psth_pct'] = np.nan
    summary.to_csv(output/'test_summary.csv', index=False)
    kernels = model.H.detach().cpu().numpy()[:, 0]
    pd.DataFrame(kernels.T, columns=[f'kernel_{i+1}' for i in range(len(kernels))],
                 index=pd.Index(np.arange(kernels.shape[1])*source_cfg.bin_size_s, name='lag_s')).to_csv(output/'kernels.csv')
    save_checkpoint(dict(spec=spec, state_dict=cpu_state(model), background=background,
                         unit_ids=units.global_unit_id.to_list(), bin_size_s=source_cfg.bin_size_s), output/'model.pt')
    resolved['elapsed_run_seconds'] = time.monotonic()-started
    OmegaConf.save(OmegaConf.merge(cfg, {'resolved': resolved}), output/'config.yaml')
    from src.experiments.responses.dunl_search_plot import draw
    draw(output)
    print('Complete:', spec, '\n'+summary.to_string(index=False), flush=True)

