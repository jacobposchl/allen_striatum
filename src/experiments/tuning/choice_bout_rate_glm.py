"""Choice-window OLS contrasts, blocked validation, and time-trend sensitivity."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials, selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.cell_type_firing_distributions import (
    interval_counts, window_coverage,
)
from src.experiments.tuning.choice_rate_plots import draw_scatter, draw_diagnostics


def trial_design(trials, hemisphere, degree=0):
    """Main effects average rate contrasts equally over the other factor."""
    if hemisphere not in ('Left', 'Right'):
        raise ValueError('A known hemisphere is required for ipsilateral contrasts')
    ipsilateral = trials.choice_side.to_numpy() == (0 if hemisphere == 'Left' else 1)
    side = ipsilateral.astype(float) - .5
    outcome = trials.rewarded.to_numpy(float) - .5
    cue = trials.cue_s.to_numpy(float)
    time = 2 * (cue - cue.min()) / max(np.ptp(cue), 1.) - 1
    names = ['intercept', 'side', 'outcome', 'interaction']
    columns = [np.ones(len(trials)), side, outcome, side * outcome]
    for power in range(1, degree + 1):
        names.append(f'time_{power}')
        columns.append(time ** power)
    return np.column_stack(columns), names


def block_covariance(rates, predicted, design, blocks):
    """OLS sandwich, clustering consecutive trials, with CR1 correction."""
    groups, inverse = np.unique(blocks, return_inverse=True)
    n, p = design.shape
    if len(groups) <= p or n <= p:
        raise ValueError('Insufficient independent blocks for the fitted design')
    scores = design * (rates - predicted)[:, None]
    grouped = np.zeros((len(groups), p))
    np.add.at(grouped, inverse, scores)
    bread = np.linalg.inv(design.T @ design)
    correction = len(groups) / (len(groups) - 1) * (n - 1) / (n - p)
    covariance = correction * bread @ (grouped.T @ grouped) @ bread
    return (covariance + covariance.T) / 2


def fit_model(rates, design, conditions):
    """Estimate firing-rate contrasts; silent conditions are valid observations."""
    if any(not np.any(conditions == condition) for condition in range(4)):
        return None, 'missing_condition'
    if len(rates) <= design.shape[1] or np.linalg.matrix_rank(design) != design.shape[1]:
        return None, 'rank_deficient'
    coefficients = np.linalg.lstsq(design, rates, rcond=None)[0]
    return coefficients, 'fit'


def chronological_folds(blocks, n_folds, guard_blocks):
    """Each block is held out once; neighboring blocks are excluded from training."""
    unique = np.unique(blocks)
    if len(unique) < n_folds:
        raise ValueError('Fewer trial blocks than validation folds')
    for fold, test_blocks in enumerate(np.array_split(unique, n_folds)):
        test = np.isin(blocks, test_blocks)
        train = ((blocks < test_blocks.min() - guard_blocks)
                 | (blocks > test_blocks.max() + guard_blocks))
        yield fold, train, test


def validate_prediction(rates, design, conditions, folds, min_condition_trials):
    """Score held-out rates against the mean estimated exclusively on training trials."""
    rows, predictions = [], []
    for fold, train, test in folds:
        train_counts = np.bincount(conditions[train], minlength=4)
        test_counts = np.bincount(conditions[test], minlength=4)
        row = dict(fold=fold, train_trials=int(train.sum()), test_trials=int(test.sum()),
                   sparse_train=bool(train_counts.min() < min_condition_trials),
                   sparse_test=bool(test_counts.min() < min_condition_trials),
                   model_sse=np.nan, baseline_sse=np.nan, mse_gain=np.nan)
        for condition in range(4):
            row[f'train_condition_{condition}_trials'] = int(train_counts[condition])
            row[f'test_condition_{condition}_trials'] = int(test_counts[condition])
        coefficients, row['status'] = fit_model(rates[train], design[train], conditions[train])
        if coefficients is not None:
            predicted = design[test] @ coefficients
            baseline = float(rates[train].mean())
            row['baseline_rate_hz'] = baseline
            for term, beta in zip(['intercept', 'side', 'outcome', 'interaction'], coefficients):
                row[f'{term}_beta'] = float(beta)
            row['model_sse'] = float(np.sum((rates[test] - predicted)**2))
            row['baseline_sse'] = float(np.sum((rates[test] - baseline)**2))
            row['mse_gain'] = (row['baseline_sse'] - row['model_sse']) / test.sum()
            predictions.append(dict(fold=fold, trial_index=np.flatnonzero(test),
                                    observed_rate_hz=rates[test], predicted_rate_hz=predicted,
                                    baseline_rate_hz=baseline))
        rows.append(row)
    return rows, predictions


def prepare_trials(recording, cfg):
    raw, _ = audit_trials(recording)
    audit = raw[['stored_trial_index', 'id', 'animal_response', 'rewarded',
                 'goCue_start_time', 'choice_time', 'exclusion_reason']].rename(
        columns={'id': 'trial_id', 'animal_response': 'choice_side',
                 'goCue_start_time': 'cue_s', 'choice_time': 'choice_s',
                 'exclusion_reason': 'status'}).copy()
    audit.loc[audit.status.eq(''), 'status'] = 'no_response'
    audit.loc[raw.usable & raw.animal_response.isin([0, 1]), 'status'] = 'included'
    audit['window_start_s'] = audit.choice_s + float(cfg.window_s[0])
    audit['window_stop_s'] = audit.choice_s + float(cfg.window_s[1])
    cues = np.sort(raw.goCue_start_time.dropna().to_numpy())
    next_cue = np.r_[cues, np.inf][np.searchsorted(cues, audit.cue_s, side='right')]
    crosses = audit.window_stop_s.to_numpy() > next_cue
    audit.loc[audit.status.eq('included') & crosses, 'status'] = 'crosses_next_cue'
    # Require the entire requested interval; do not shorten windows at gaps.
    audit['window_seconds'] = audit.window_stop_s - audit.window_start_s
    bounds = audit[['window_start_s', 'window_stop_s']].to_numpy(float)
    positive = np.isfinite(bounds).all(axis=1) & (audit.window_seconds.to_numpy() > 0)
    audit.loc[audit.status.eq('included') & ~positive, 'status'] = 'invalid_neural_window'
    exposure = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
    covered = window_coverage(bounds + float(recording.info['origin_s']), exposure)
    audit.loc[audit.status.eq('included') & ~covered, 'status'] = 'incomplete_neural_window'
    audit['block'] = audit.stored_trial_index // int(cfg.uncertainty.block_trials)
    chosen = audit.loc[audit.status.eq('included')].sort_values('stored_trial_index').reset_index(drop=True)
    if chosen.empty:
        raise ValueError(f'No eligible neural windows: {recording.path.stem}')
    if (chosen.window_start_s.to_numpy()[1:] < chosen.window_stop_s.to_numpy()[:-1]).any():
        raise ValueError('Neural windows overlap across trials')
    return audit, chosen


def fit_session(recording, cfg):
    selection, units = selected_units(recording, regions=list(cfg.regions), unit_filters=cfg.unit_filters)
    units = units.loc[units.label.isin(cfg.labels)]
    if units.empty:
        return [], [], [], None, None
    audit, trials = prepare_trials(recording, cfg)
    audit.insert(0, 'recording', recording.path.stem)
    duration = trials.window_seconds.to_numpy(float)
    blocks = trials.block.to_numpy(int)
    conditions = (2 * trials.choice_side + trials.rewarded).to_numpy(int)
    windows = trials[['window_start_s', 'window_stop_s']].to_numpy(float) + float(recording.info['origin_s'])
    folds = list(chronological_folds(blocks, int(cfg.validation.folds), int(cfg.validation.guard_blocks)))
    designs = {side: trial_design(trials, side, int(cfg.time_sensitivity.degree))
               for side in ('Left', 'Right')}
    rows, validation, predictions = [], [], []
    for unit in units.itertuples():
        known = np.isfinite(unit.ccf_ml) and unit.ccf_ml != cfg.ccf_ml_midline_um
        hemisphere = ('Left' if unit.ccf_ml < cfg.ccf_ml_midline_um else 'Right') if known else 'Unknown'
        row = dict(global_unit_id=unit.global_unit_id, recording=recording.path.stem,
                   animal=unit.animal, session=unit.session, unit_id=unit.id,
                   region=unit.ccf_acronym, label=unit.label, sorting=unit.decoder_label,
                   group='Untagged' if unit.label == 'Unlabeled' else f'{unit.ccf_acronym}-{unit.label}',
                   ccf_ml=unit.ccf_ml, ccf_dv=unit.ccf_dv, ccf_ap=unit.ccf_ap,
                   hemisphere=hemisphere, trials=len(trials), blocks=len(np.unique(blocks)),
                   window_seconds=float(duration.sum()), plotted=False, status='unknown_hemisphere',
                   side_t=np.nan, outcome_t=np.nan, interaction_t=np.nan, cv_complete=False,
                   cv_valid_folds=0, cv_mse_gain=np.nan, cv_relative_mse_gain=np.nan)
        rows.append(row)
        if not known:
            continue
        time_design, terms = designs[hemisphere]
        design = time_design[:, :4]
        spikes = recording.spikes(int(unit.source_unit_row))
        if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
            raise ValueError(f'Invalid spike timestamps: {unit.global_unit_id}')
        counts = interval_counts(spikes, windows)
        rates = counts / duration
        row['spikes'] = int(counts.sum())
        row['pooled_rate_hz'] = float(counts.sum() / duration.sum())
        coefficients, row['status'] = fit_model(rates, design, conditions)
        if coefficients is None:
            continue
        for term, beta in zip(terms[:4], coefficients):
            row[f'{term}_beta'] = float(beta)
        row['uncertainty_status'] = 'available'
        try:
            covariance = block_covariance(rates, design @ coefficients, design, blocks)
            standard_error = np.sqrt(np.maximum(np.diag(covariance), 0))
            for j, term in enumerate(terms[:4]):
                row[f'{term}_se'] = float(standard_error[j])
                row[f'{term}_t'] = (float(coefficients[j] / standard_error[j])
                                    if standard_error[j] > 1e-12 else np.nan)
            row['plotted'] = bool(np.isfinite([row[f'{term}_t'] for term in terms[1:4]]).all())
            if not row['plotted']:
                row['uncertainty_status'] = 'zero_residual_variance'
        except (ValueError, np.linalg.LinAlgError):
            row['uncertainty_status'] = 'unavailable'
        adjusted, row['time_sensitivity_status'] = fit_model(rates, time_design, conditions)
        if adjusted is not None:
            for j, term in enumerate(terms):
                row[f'time_adjusted_{term}_beta'] = float(adjusted[j])
                if 0 < j < 4:
                    row[f'{term}_time_delta_hz'] = float(adjusted[j] - coefficients[j])
        cv, held_out = validate_prediction(rates, design, conditions, folds,
                                           int(cfg.validation.min_condition_trials_warning))
        validation.extend(dict(global_unit_id=unit.global_unit_id, recording=recording.path.stem,
                               **part) for part in cv)
        for part in held_out:
            indices = part.pop('trial_index')
            predictions.append(pd.DataFrame(dict(global_unit_id=unit.global_unit_id,
                                recording=recording.path.stem,
                                stored_trial_index=trials.stored_trial_index.to_numpy()[indices],
                                condition=conditions[indices], block=blocks[indices], **part)))
        row['cv_complete'] = all(part['status'] == 'fit' for part in cv)
        row['cv_valid_folds'] = sum(part['status'] == 'fit' for part in cv)
        row['cv_sparse_train'] = any(part['sparse_train'] for part in cv)
        row['cv_sparse_test'] = any(part['sparse_test'] for part in cv)
        if row['cv_complete']:
            model_sse = sum(part['model_sse'] for part in cv)
            baseline_sse = sum(part['baseline_sse'] for part in cv)
            row['cv_mse_gain'] = (baseline_sse - model_sse) / len(rates)
            row['cv_relative_mse_gain'] = 1 - model_sse / baseline_sse if baseline_sse > 0 else np.nan
            for term in terms[1:4]:
                values = np.array([part[f'{term}_beta'] for part in cv])
                row[f'{term}_fold_median'] = float(np.median(values))
                row[f'{term}_fold_min'] = float(values.min())
                row[f'{term}_fold_max'] = float(values.max())
                row[f'{term}_fold_sign_consistent'] = bool(np.all(values > 0) or np.all(values < 0))
    support = dict(recording=recording.path.stem, source_identity=recording.identity,
                   source_units=len(selection), eligible_units=len(units),
                   raw_trials=len(audit), eligible_trials=len(trials), blocks=len(np.unique(blocks)))
    for side in (0, 1):
        for reward in (0, 1):
            use = (trials.choice_side == side) & (trials.rewarded == reward)
            name = f"{'left' if side == 0 else 'right'}_{'reward' if reward else 'omission'}"
            support[f'{name}_trials'] = int(use.sum())
            support[f'{name}_blocks'] = int(trials.loc[use, 'block'].nunique())
    return rows, validation, predictions, audit, support


def run(cfg):
    if cfg.trial_filter_policy != 'existing_history_aware_audit' or cfg.window != 'choice_lick':
        raise ValueError('This analysis requires audited, fixed choice-lick windows')
    window = np.asarray(cfg.window_s, float)
    if window.shape != (2,) or not np.isfinite(window).all() or window[1] <= window[0]:
        raise ValueError('Choice-lick window must contain finite increasing endpoints')
    fixed = dict(estimator='ols', response='firing_rate_hz',
                 side_coding='ipsilateral_0.5_contralateral_minus0.5',
                 outcome_coding='reward_0.5_omission_minus0.5', interaction=True)
    if any(cfg.model[key] != value for key, value in fixed.items()):
        raise ValueError('This analysis requires the configured factorial OLS model')
    if (cfg.uncertainty.method != 'cluster_sandwich_CR1'
            or cfg.validation.split != 'contiguous_chronological_block_groups'
            or cfg.validation.baseline != 'training_mean_rate'):
        raise ValueError('Unsupported uncertainty or validation protocol')
    if (cfg.uncertainty.block_trials < 1 or cfg.validation.folds < 2
            or cfg.validation.guard_blocks < 0 or not 1 <= cfg.time_sensitivity.degree <= 3
            or cfg.validation.min_condition_trials_warning < 1):
        raise ValueError('Invalid block, fold, or session-time settings')
    cfg.unit_filters = load_unit_filters(cfg.get('unit_filters'))
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise FileNotFoundError(f'No recordings in {cfg.recording_root}')
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    rows, validation, predictions, audits, support = [], [], [], [], []
    with threadpool_limits(limits=1):
        for path in paths:
            with Recording(path) as recording:
                units, folds, held_out, audit, session = fit_session(recording, cfg)
            if session is None:
                continue
            rows.extend(units)
            validation.extend(folds)
            predictions.extend(held_out)
            audits.append(audit)
            support.append(session)
            print(f"{path.stem}: {sum(row['status'] == 'fit' for row in units)}/{len(units)} fits; "
                  f"{session['eligible_trials']} trials", flush=True)
    data = pd.DataFrame(rows)
    if data.empty or data.global_unit_id.duplicated().any():
        raise ValueError('Expected nonempty unique neuron identities')
    data.to_csv(output / 'unit_contrasts.csv', index=False)
    cv = pd.DataFrame(validation)
    cv.to_csv(output / 'crossvalidation_folds.csv', index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(output / 'held_out_predictions.csv', index=False)
    pd.concat(audits, ignore_index=True).to_csv(output / 'trial_audit.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'session_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    draw_scatter(data, output / 'side_outcome_contrasts.png')
    draw_diagnostics(data, output)
    print(data.groupby(['group', 'status']).size().to_string())
    validated = data.loc[data.cv_complete]
    print(f"Validation: {len(validated)}/{len(data)} complete; "
          f"{validated.cv_mse_gain.gt(0).sum()} improve over training-mean baseline; "
          f"median relative MSE improvement {validated.cv_relative_mse_gain.median():.3%}")
    return data
