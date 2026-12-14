"""Matched missing-bin prediction and descriptive all-bin reconstruction checks."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.shared_temporal_factors import fit_basis, infer_weights, time_masks


def smoothing_weights(bins, observed, sigma_bins):
    """Normalized Gaussian interpolation using only available source bins."""
    if sigma_bins <= 0 or not np.any(observed):
        raise ValueError('Smoothing needs a positive width and observed bins')
    distance = np.arange(bins)[:, None]-np.flatnonzero(observed)[None, :]
    log_weights = -.5*(distance/sigma_bins)**2
    # Subtracting the maximum prevents underflow in wide missing intervals.
    weights = np.exp(log_weights-log_weights.max(axis=1, keepdims=True))
    return weights/weights.sum(axis=1, keepdims=True)


def masked_scores(sessions, model, rank, ridge, cfg, candidates, split, examples=False):
    masks = time_masks(model['basis'].shape[1], cfg)
    basis = model['basis'][:rank]
    records, curves = [], []
    seen = set()
    for session in sessions:
        ids = np.flatnonzero(session['split'] == split)
        idx = session['indices']
        sums = {name: np.zeros(len(idx)) for name in ['constant', 'unit_psth', 'factors', *candidates]}
        denominator = 0
        for phase, (observed, target) in enumerate(masks):
            selected = ids[(ids+int(cfg.seed)) % len(masks) == phase]
            if not len(selected):
                continue
            k, bins = len(selected), len(observed)
            y = (session['counts'][:, selected].astype(float)/cfg.bin_size_s
                 /model['scales'][idx, None, None]).reshape(-1, bins)
            prior = np.repeat(model['prior'][idx, :rank], k, axis=0)
            factor, _, _ = infer_weights(y, basis, prior, observed, ridge)
            constant = np.broadcast_to(y[:, observed].mean(axis=1, keepdims=True), y.shape)
            psth = np.repeat(model['mean_shape'][idx], k, axis=0)
            psth += (y[:, observed]-psth[:, observed]).mean(axis=1, keepdims=True)
            predictions = dict(constant=constant, unit_psth=psth, factors=factor)
            for name, spec in candidates.items():
                weights = smoothing_weights(bins, observed, spec['sigma_s']/cfg.bin_size_s)
                if spec['kind'] == 'smoothing':
                    prediction = y[:, observed] @ weights.T
                else:
                    prediction = psth+spec['strength']*((y-psth)[:, observed] @ weights.T)
                predictions[name] = prediction
            for name, prediction in predictions.items():
                error = ((y[:, target]-prediction[:, target])**2).sum(axis=1)
                sums[name] += error.reshape(len(idx), k).sum(axis=1)
            denominator += k*target.sum()
            if examples:
                for label in ['D1', 'D2', 'Unlabeled']:
                    eligible = np.flatnonzero(session['units'].label.eq(label))
                    if label in seen or not len(eligible) or k < 2:
                        continue
                    local, trial = eligible[len(eligible)//2], k//3
                    row = local*k+trial
                    scale = model['scales'][idx[local]]
                    curves.append(dict(label=label, unit_id=session['units'].iloc[local].id,
                        unit_index=int(idx[local]), source_trial_row=int(session['trials'].iloc[selected[trial]].source_trial_row),
                        raw=y[row]*scale, observed=observed, target=target,
                        predictions={name: pred[row]*scale for name, pred in predictions.items()}))
                    seen.add(label)
        for name, errors in sums.items():
            records.extend(dict(unit_index=int(index), method=name, mse=float(error/denominator))
                           for index, error in zip(idx, errors))
    return pd.DataFrame(records), curves


def reconstruction_scores(sessions, model, rank, ridge, cfg, evaluation, candidates, curves):
    """All bins inform every fit: these are compression metrics, not predictions."""
    records = []
    for session in sessions:
        selected = np.flatnonzero(session['split'] == 'test')
        idx = session['indices']
        k, bins = len(selected), model['basis'].shape[1]
        observed = np.ones(bins, bool)
        y = (session['counts'][:, selected].astype(float)/cfg.bin_size_s
             /model['scales'][idx, None, None]).reshape(-1, bins)
        reference = gaussian_filter1d(y, evaluation.display_sigma_s/cfg.bin_size_s, axis=1)
        temporal_energy = ((reference-reference.mean(axis=1, keepdims=True))**2).mean(axis=1)
        psth = np.repeat(model['mean_shape'][idx], k, axis=0)
        psth += (y-psth).mean(axis=1, keepdims=True)
        predictions = dict(unit_psth=psth)
        for name, n, penalty in [('factors', rank, ridge), ('factors_unshrunk', rank, 0.),
                                 ('factors_high_rank', int(evaluation.diagnostic_rank), 0.)]:
            prior = np.repeat(model['prior'][idx, :n], k, axis=0)
            predictions[name] = infer_weights(y, model['basis'][:n], prior, observed, penalty)[0]
        for name, spec in candidates.items():
            weights = smoothing_weights(bins, observed, spec['sigma_s']/cfg.bin_size_s)
            predictions[name] = (y @ weights.T if spec['kind'] == 'smoothing' else
                                psth+spec['strength']*((y-psth) @ weights.T))
        for name, prediction in predictions.items():
            raw_error = ((y-prediction)**2).mean(axis=1).reshape(len(idx), k).mean(axis=1)
            smooth_error = ((reference-prediction)**2).mean(axis=1).reshape(len(idx), k).mean(axis=1)
            energy = temporal_energy.reshape(len(idx), k).mean(axis=1)
            records.extend(dict(unit_index=int(index), method=name, raw_mse=float(a),
                                smoothed_mse=float(b), smoothed_temporal_energy=float(c))
                           for index, a, b, c in zip(idx, raw_error, smooth_error, energy))
        for curve in curves:
            match = np.flatnonzero(idx == curve['unit_index'])
            if not len(match):
                continue
            trial = np.flatnonzero(session['trials'].iloc[selected].source_trial_row.to_numpy()
                                   == curve['source_trial_row']).item()
            row = match.item()*k+trial
            scale = model['scales'][curve['unit_index']]
            curve['full_predictions'] = {name: pred[row]*scale for name, pred in predictions.items()}
    return pd.DataFrame(records)


def draw_results(summary, curves, times, cfg, evaluation, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    names = ['unit_psth', 'factors', 'smoothing', 'psth_residual_smoothing']
    labels = ['Unit PSTH + offset', '6 temporal factors', 'Local smoothing', 'PSTH + local residual']
    values = summary.set_index('method').loc[names, 'gain_over_constant_pct'].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.3), layout='constrained')
    bars = ax.barh(labels, values, color=['#999999', '#8e5b9f', '#3e8b70', '#477f99'])
    ax.bar_label(bars, fmt='%.2f%%', padding=4)
    ax.invert_yaxis()
    ax.axvline(0, color='.4', lw=.7)
    ax.set(xlabel='Held-out error reduction vs trial constant (%)', title='Prediction of missing time bins')
    ax.set_xlim(min(0, values.min())-1, max(0, values.max())+1.7)
    ax.grid(axis='x', alpha=.15)
    fig.savefig(output/'prediction_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, len(curves), figsize=(12, 5), sharex=True, layout='constrained')
    colors = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#777777'}
    for col, curve in enumerate(curves):
        for row in range(2):
            ax = axes[row, col]
            ax.plot(times, gaussian_filter1d(curve['raw'], evaluation.display_sigma_s/cfg.bin_size_s),
                    color='.65', lw=1.1, label='Spikes smoothed 100 ms')
            predictions = curve['predictions'] if row == 0 else curve['full_predictions']
            ax.plot(times, predictions['factors'], color='#8e5b9f', lw=1.5, label='6 factors')
            if row == 0:
                ax.plot(times, predictions['psth_residual_smoothing'], color='#3e8b70', lw=1.2,
                        label='PSTH + local residual')
                for mask, color, alpha in [(~curve['observed'], '.5', .08), (curve['target'], '#8e5b9f', .13)]:
                    ax.fill_between(times, 0, 1, where=mask, step='mid', transform=ax.get_xaxis_transform(),
                                    color=color, alpha=alpha, linewidth=0)
            else:
                ax.plot(times, predictions['factors_unshrunk'], color='#3e8b70', lw=1.2, label='6 factors, no shrinkage')
            ax.axvline(0, color='.3', ls=':', lw=.8)
            ax.grid(alpha=.15)
            if col == 0:
                ax.set_ylabel(('Missing-bin prediction' if row == 0 else 'All-bin reconstruction')+'\nRate (Hz)')
            if row == 1:
                ax.set_xlabel('Time from go cue (s)')
        axes[0, col].set_title(f"{curve['label']} · unit {curve['unit_id']} · trial {curve['source_trial_row']}",
                               color=colors[curve['label']])
    for row in range(2):
        axes[row, -1].legend(fontsize=7, frameon=False, loc='upper right')
    fig.savefig(output/'prediction_vs_reconstruction.png', dpi=180)
    plt.close(fig)


def run(evaluation):
    require_compute()
    source, output = resolve(evaluation.source), resolve(evaluation.output)
    cfg = OmegaConf.load(source/'config.yaml')
    current_filters = load_unit_filters()
    if OmegaConf.to_container(cfg.unit_filters) != current_filters:
        raise ValueError('Source eligibility differs from the current shared filters; refit first')
    output.mkdir(parents=True, exist_ok=True)
    sessions, units, support, edges = collect_trials(cfg)
    saved_units = pd.read_csv(source/'units.csv')
    np.testing.assert_array_equal(units.global_unit_id.astype(str), saved_units.global_unit_id.astype(str))
    pd.testing.assert_frame_equal(support, pd.read_csv(source/'session_support.csv'), check_dtype=False)
    rank = int(cfg.resolved_analysis.summary.selected_rank)
    ridge = float(cfg.resolved_analysis.summary.selected_ridge)
    candidates = {}
    for sigma in evaluation.smoothing_sigma_s:
        candidates[f'smoothing_{sigma:g}'] = dict(kind='smoothing', sigma_s=float(sigma))
        for strength in evaluation.residual_smoothing_strengths:
            candidates[f'residual_{sigma:g}_{strength:g}'] = dict(kind='residual', sigma_s=float(sigma), strength=float(strength))
    print('Selecting smoothing settings using validation trials only.', flush=True)
    initial = fit_basis(sessions, cfg)
    validation, _ = masked_scores(sessions, initial, rank, ridge, cfg, candidates, 'validation')
    validation_summary = validation.groupby('method', as_index=False).mse.mean()
    selected = {}
    for family, prefix in [('smoothing', 'smoothing_'), ('psth_residual_smoothing', 'residual_')]:
        best = validation_summary.loc[validation_summary.method.str.startswith(prefix)].sort_values('mse').iloc[0]
        selected[family] = candidates[best.method]
    print(f'Validation choices: {selected}', flush=True)
    model = fit_basis(sessions, cfg, allowed=('train', 'validation'))
    saved = np.load(source/'model.npz')
    for key in ['basis', 'prior', 'scales']:
        actual = model[key][:rank] if key == 'basis' else model[key][:, :rank] if key == 'prior' else model[key]
        np.testing.assert_allclose(actual, saved[key], rtol=1e-8, atol=1e-9)
    test, curves = masked_scores(sessions, model, rank, ridge, cfg, selected, 'test', examples=True)
    original = pd.read_csv(source/'test_scores.csv').sort_values('unit_index')
    reproduced = test[test.method.eq('factors')].sort_values('unit_index')
    np.testing.assert_allclose(reproduced.mse, original.model_mse, rtol=1e-8, atol=1e-9)
    print('Original model and test errors reproduced exactly. Evaluating all-bin reconstruction.', flush=True)
    full = reconstruction_scores(sessions, model, rank, ridge, cfg, evaluation, selected, curves)
    test = test.merge(units[['unit_index', 'label', 'animal']], on='unit_index', validate='many_to_one')
    wide = test.pivot(index='unit_index', columns='method', values='mse')
    summary = test.groupby('method', as_index=False).mse.mean()
    for i, row in summary.iterrows():
        per_unit_gain = 1-wide[row.method]/wide.unit_psth
        summary.loc[i, 'gain_over_constant_pct'] = 100*(1-row.mse/wide.constant.mean())
        summary.loc[i, 'gain_over_psth_pct'] = 100*(1-row.mse/wide.unit_psth.mean())
        summary.loc[i, 'median_unit_gain_over_psth_pct'] = 100*per_unit_gain.median()
        summary.loc[i, 'units_beating_psth_pct'] = 100*(per_unit_gain > 0).mean()
    full_summary = full.groupby('method', as_index=False)[['raw_mse', 'smoothed_mse', 'smoothed_temporal_energy']].mean()
    full_summary['smoothed_curve_variance_explained_pct'] = 100*(1-full_summary.smoothed_mse/full_summary.smoothed_temporal_energy)
    validation_summary.to_csv(output/'validation.csv', index=False)
    test.to_csv(output/'test_unit_scores.csv', index=False)
    summary.to_csv(output/'test_summary.csv', index=False)
    full.to_csv(output/'reconstruction_unit_scores.csv', index=False)
    full_summary.to_csv(output/'reconstruction_summary.csv', index=False)
    evaluation['resolved'] = dict(source_config=OmegaConf.to_container(cfg), selected_baselines=selected,
        original_scores_reproduced=True, all_bin_metrics='descriptive_only_coefficients_inferred_from_all_test_bins',
        smoothing_reference='100_ms_Gaussian_smoothed_spikes_not_ground_truth_rate',
        example_selection='same_fixed_unit_and_trial_positions_as_original_first_examples')
    OmegaConf.save(evaluation, output/'config.yaml')
    draw_results(summary, curves, (edges[:-1]+edges[1:])/2, cfg, evaluation, output)
    print(summary.to_string(index=False), flush=True)
    print(full_summary.to_string(index=False), flush=True)
