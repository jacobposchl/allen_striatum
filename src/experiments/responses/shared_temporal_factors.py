"""Smooth signed time-mode factorization; each neuron/trial has independent weights.

An orthogonal temporal dictionary fixes the rotation convention. Constant rate
is fitted separately. Ridge shrinks trial weights toward training unit means.
Validation predicts raw, unsmoothed masked bins on separate chronological trials.
"""
import gzip

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.fft import dct
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shared_temporal_data import collect_trials


def fit_basis(sessions, cfg, allowed=('train',), half=None):
    bins = sessions[0]['counts'].shape[-1]
    q = dct(np.eye(bins), axis=0, norm='ortho')[1:int(cfg.temporal_basis_size)+1].T
    n_units = sum(len(s['units']) for s in sessions)
    covariance = np.zeros((q.shape[1], q.shape[1]))
    scales = np.empty(n_units)
    means = np.empty((n_units, bins))
    dt = float(cfg.bin_size_s)
    for session in sessions:
        keep = np.isin(session['split'], allowed)
        if half is not None:
            keep &= (np.arange(len(keep))//10) % 2 == half
        if keep.sum() < 2:
            raise ValueError('Insufficient training trials')
        for local, index in enumerate(session['indices']):
            counts = session['counts'][local, keep].astype(float)
            # Poisson noise standard deviation in Hz, with a half-count prior.
            scale = np.sqrt((counts.sum()+.5)/(counts.size*dt)/dt)
            rates = counts/dt/scale
            projected = rates @ q
            covariance += projected.T @ projected / len(projected) / n_units
            scales[index] = scale
            means[index] = rates.mean(axis=0) @ q @ q.T
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order].T @ q.T * np.sqrt(bins)
    signs = np.sign(basis[np.arange(len(basis)), np.argmax(abs(basis), axis=1)])
    basis *= signs[:, None]
    return dict(basis=basis, eigenvalues=eigenvalues[order], scales=scales,
                mean_shape=means, prior=means @ basis.T / bins)


def infer_weights(y, basis, prior, observed, ridge):
    """Only observed columns influence inferred offsets and component weights."""
    design = np.vstack([np.ones(y.shape[1]), basis])
    local = design[:, observed]
    residual = y[:, observed] - prior @ basis[:, observed]
    gram = local @ local.T / observed.sum()
    gram[1:, 1:] += float(ridge)*np.eye(len(basis))
    rhs = residual @ local.T / observed.sum()
    delta = np.linalg.solve(gram, rhs.T).T
    weights = prior + delta[:, 1:]
    prediction = delta[:, :1] + weights @ basis
    return prediction, delta[:, 0], weights


def time_masks(bins, cfg):
    block = round(float(cfg.mask_block_s)/cfg.bin_size_s)
    guard = round(float(cfg.mask_guard_s)/cfg.bin_size_s)
    if block < 1 or guard < 0 or cfg.mask_phases < 3:
        raise ValueError('Invalid temporal masking configuration')
    assignment = np.arange(bins)//block % int(cfg.mask_phases)
    masks = []
    for phase in range(int(cfg.mask_phases)):
        test = assignment == phase
        excluded = binary_dilation(test, iterations=guard) if guard else test
        observed = ~excluded
        if not test.any() or observed.sum() <= max(cfg.ranks)+1:
            raise ValueError('Insufficient observed bins for candidate ranks')
        masks.append((observed, test))
    return masks


def evaluate(sessions, model, rank, ridge, split, cfg, examples=False):
    basis = model['basis'][:rank]
    masks = time_masks(basis.shape[1], cfg)
    records, example_rows = [], []
    seen_labels = set()
    for session in sessions:
        trial_ids = np.flatnonzero(session['split'] == split)
        idx = session['indices']
        u = len(idx)
        sums = np.zeros((u, 6))
        denominators = np.zeros(u)
        for phase, (observed, target) in enumerate(masks):
            selected = trial_ids[(trial_ids+int(cfg.seed)) % len(masks) == phase]
            if not len(selected):
                continue
            k = len(selected)
            y = session['counts'][:, selected].astype(float)/cfg.bin_size_s/model['scales'][idx, None, None]
            flat = y.reshape(-1, y.shape[-1])
            prior = np.repeat(model['prior'][idx, :rank], k, axis=0)
            pred, _, _ = infer_weights(flat, basis, prior, observed, ridge)
            constant = flat[:, observed].mean(axis=1, keepdims=True)
            fixed = prior @ basis
            fixed += (flat[:, observed]-fixed[:, observed]).mean(axis=1, keepdims=True)
            psth = np.repeat(model['mean_shape'][idx], k, axis=0)
            psth += (flat[:, observed]-psth[:, observed]).mean(axis=1, keepdims=True)
            errors = [np.sum((flat[:, target]-p[:, target])**2, axis=1) for p in [pred, fixed, psth]]
            baseline_error = np.sum((flat[:, target]-constant)**2, axis=1)
            per_row = np.stack([*errors, baseline_error, np.sum(pred[:, target] < 0, axis=1),
                                np.sum(flat[:, target]**2, axis=1)], axis=1)
            sums += per_row.reshape(u, k, 6).sum(axis=1)
            denominators += k*target.sum()
            if examples:
                pred_hz = pred.reshape(u, k, -1)*model['scales'][idx, None, None]
                for label in ['D1', 'D2', 'Unlabeled']:
                    eligible = np.flatnonzero(session['units'].label.eq(label))
                    if label not in seen_labels and len(eligible) and k >= 2:
                        # Fixed unit-ID ordering and trial positions, never selected by fit quality.
                        local = eligible[len(eligible)//2]
                        for j in [k//3, 2*k//3]:
                            example_rows.append(dict(label=label, unit_id=session['units'].iloc[local].id,
                                recording=session['units'].iloc[local].recording_file,
                                trial=int(session['trials'].iloc[selected[j]].source_trial_row),
                                raw=session['counts'][local, selected[j]]/cfg.bin_size_s,
                                prediction=pred_hz[local, j], target=target.copy()))
                        seen_labels.add(label)
        for local, index in enumerate(idx):
            values = sums[local]/denominators[local]
            records.append(dict(unit_index=index, rank=rank, ridge=ridge, split=split,
                model_mse=values[0], fixed_weights_mse=values[1], unit_psth_mse=values[2],
                constant_mse=values[3], negative_prediction_fraction=values[4],
                raw_energy=values[5]))
    return pd.DataFrame(records), example_rows


def export_weights(sessions, model, rank, ridge, cfg, output):
    summaries = []
    basis = model['basis'][:rank]
    observed = np.ones(basis.shape[1], bool)
    with gzip.open(output/'trial_weights.csv.gz', 'wt') as handle:
        first = True
        for session in sessions:
            for local, index in enumerate(session['indices']):
                y = session['counts'][local].astype(float)/cfg.bin_size_s/model['scales'][index]
                prior = np.repeat(model['prior'][index, None, :rank], len(y), axis=0)
                _, offset, weights = infer_weights(y, basis, prior, observed, ridge)
                weights *= model['scales'][index]
                offset *= model['scales'][index]
                frame = pd.DataFrame(dict(unit_index=index,
                    source_trial_row=session['trials'].source_trial_row.to_numpy(),
                    split=session['split'], baseline_hz=session['baseline_hz'][local],
                    offset_hz=offset, response_offset_from_baseline_hz=offset-session['baseline_hz'][local]))
                for r in range(rank):
                    frame[f'component_{r+1}_hz'] = weights[:, r]
                frame.to_csv(handle, index=False, header=first)
                first = False
                record = dict(unit_index=index, trials=len(y), noise_scale_hz=model['scales'][index],
                              mean_baseline_hz=session['baseline_hz'][local].mean(),
                              mean_response_hz=offset.mean())
                for r in range(rank):
                    record[f'component_{r+1}_mean_hz'] = weights[:, r].mean()
                    record[f'component_{r+1}_sd_hz'] = weights[:, r].std()
                    record[f'component_{r+1}_mean_scaled'] = weights[:, r].mean()/model['scales'][index]
                summaries.append(record)
    return pd.DataFrame(summaries)


def run(cfg):
    require_compute()
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    if not 0 < cfg.train_fraction < cfg.train_fraction+cfg.validation_fraction < 1:
        raise ValueError('Invalid trial split fractions')
    if min(cfg.ranks) != 0 or max(cfg.ranks) > cfg.temporal_basis_size or not 0 < cfg.retained_validation_gain <= 1:
        raise ValueError('Invalid candidate ranks or gain-retention threshold')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    sessions, units, support, edges = collect_trials(cfg)
    if cfg.temporal_basis_size >= len(edges)-1:
        raise ValueError('Temporal basis must exclude the constant and use fewer than all bins')
    print(f'Fitting shared bases on {len(units)} units; equal unit weighting.', flush=True)
    initial = fit_basis(sessions, cfg)
    results = []
    for rank in cfg.ranks:
        for ridge in ([0.] if rank == 0 else cfg.coefficient_ridges):
            scores, _ = evaluate(sessions, initial, int(rank), float(ridge), 'validation', cfg)
            results.append(scores)
        print(f'Validated rank {rank}.', flush=True)
    validation = pd.concat(results, ignore_index=True)
    curve = validation.groupby(['rank', 'ridge'], as_index=False)[
        ['model_mse', 'constant_mse', 'fixed_weights_mse', 'unit_psth_mse']].mean()
    null = float(curve.loc[curve['rank'].eq(0), 'model_mse'].iloc[0])
    best = float(curve.model_mse.min())
    threshold = best + (1-cfg.retained_validation_gain)*max(0, null-best)
    selected = curve.loc[curve.model_mse <= threshold+1e-12].sort_values(['rank', 'model_mse']).iloc[0]
    rank, ridge = int(selected['rank']), float(selected.ridge)
    print(f'Selected rank {rank}, ridge {ridge:g}; validation gain {1-selected.model_mse/null:.2%}.', flush=True)
    model = fit_basis(sessions, cfg, allowed=('train', 'validation'))
    test, examples = evaluate(sessions, model, rank, ridge, 'test', cfg, examples=True)
    halves = [fit_basis(sessions, cfg, allowed=('train', 'validation'), half=h) for h in [0, 1]]
    stability = []
    if rank:
        correlations = halves[0]['basis'][:rank] @ halves[1]['basis'][:rank].T / (len(edges)-1)
        rows, cols = linear_sum_assignment(-abs(correlations))
        cosines = np.linalg.svd(correlations, compute_uv=False)
        stability = [dict(component_half1=int(a+1), component_half2=int(b+1),
                          absolute_correlation=abs(correlations[a, b])) for a, b in zip(rows, cols)]
    else:
        cosines = np.empty(0)
    summary = dict(units=len(units), neuron_trials=sum(s['counts'].shape[0]*s['counts'].shape[1] for s in sessions),
        selected_rank=rank, selected_ridge=ridge, validation_gain_fraction=1-selected.model_mse/null,
        test_gain_over_constant=1-test.model_mse.mean()/test.constant_mse.mean(),
        test_gain_over_fixed_weights=1-test.model_mse.mean()/test.fixed_weights_mse.mean(),
        test_gain_over_unit_psth=1-test.model_mse.mean()/test.unit_psth_mse.mean(),
        negative_test_prediction_fraction=test.negative_prediction_fraction.mean(),
        minimum_split_half_subspace_cosine=float(cosines.min()) if rank else None,
        mean_split_half_component_correlation=float(np.mean([r['absolute_correlation'] for r in stability])) if rank else None)
    summary = {key: value.item() if isinstance(value, np.generic) else value
               for key, value in summary.items()}
    unit_summary = export_weights(sessions, model, rank, ridge, cfg, output)
    columns = ['unit_index', 'global_unit_id', 'animal', 'session', 'recording_file', 'id',
               'label', 'ccf_acronym', 'decoder_label', 'default_qc_behavior', 'drift_ptp']
    unit_summary = units[columns].merge(unit_summary, on='unit_index', validate='one_to_one')
    unit_summary = unit_summary.merge(test.drop(columns=['rank', 'ridge', 'split']), on='unit_index', validate='one_to_one')
    unit_summary.to_csv(output/'units.csv', index=False)
    support.to_csv(output/'session_support.csv', index=False)
    curve.to_csv(output/'validation.csv', index=False)
    test.to_csv(output/'test_scores.csv', index=False)
    pd.DataFrame(stability).to_csv(output/'component_stability.csv', index=False)
    times = (edges[:-1]+edges[1:])/2
    pd.DataFrame(model['basis'][:rank].T, index=pd.Index(times, name='time_s'),
                 columns=[f'component_{r+1}' for r in range(rank)]).to_csv(output/'temporal_shapes.csv')
    np.savez_compressed(output/'model.npz', basis=model['basis'][:rank], scales=model['scales'],
                        prior=model['prior'][:, :rank], times=times, ridge=ridge,
                        global_unit_id=units.global_unit_id.to_numpy(dtype=str))
    cfg['resolved_analysis'] = dict(model='signed_smooth_time_mode_factorization',
        training_weighting='equal_units_with_Poisson_noise_scaling',
        constant_term='separate_neuron_trial_offset', basis_normalization='zero_mean_unit_RMS',
        trial_selection='all_annotated_cues_with_complete_baseline_and_response_coverage',
        evaluation='chronological_60_20_20_with_support_purging_and_guarded_temporal_masks',
        coefficient_prior='unit_mean_from_basis_training_trials',
        exported_weights='all_bins_inferred_with_frozen_train_plus_validation_basis',
        prediction_link='identity_no_clipping', summary=summary)
    OmegaConf.save(cfg, output/'config.yaml')
    from src.experiments.responses.shared_temporal_plots import draw_results
    draw_results(unit_summary, model, rank, curve, examples, times, cfg, output)
    print(pd.Series(summary).to_string(), flush=True)
