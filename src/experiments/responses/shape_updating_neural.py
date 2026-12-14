"""Conditional shape associations and held-out checks of their explanatory power."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def groups(value, reward, switch):
    expectation = np.c_[value, value * reward]
    updating = np.c_[switch, switch * reward, switch * value, switch * reward * value]
    return expectation, updating


def ridge_prediction(x, y, train, test, alpha):
    scaler = StandardScaler().fit(x[train])
    a = np.c_[np.ones(len(train)), scaler.transform(x[train])]
    b = np.c_[np.ones(len(test)), scaler.transform(x[test])]
    penalty = np.eye(a.shape[1]) * alpha
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(a.T @ a + penalty, a.T @ y[train])
    return b @ coefficients


def crossvalidated_shapes(behavior, activity, shapes, reward, switch, value, train, test, cfg):
    """Future switch is an explanatory label here, not an available forecasting input."""
    units = activity.shape[1] // 2
    y = shapes.reshape(len(shapes), units, cfg.temporal_coefficients)
    expectation, updating = groups(value, reward, switch)
    errors = np.empty((len(test), units, 4))
    for unit in range(units):
        base = np.c_[behavior, activity[:, [unit, unit + units]]]
        designs = [base, np.c_[base, expectation], np.c_[base, expectation, updating],
                   np.c_[base, updating[:, :2]]]
        for i, x in enumerate(designs):
            predicted = ridge_prediction(x, y[:, unit], train, test, cfg.neural_ridge_alpha)
            errors[:, unit, i] = ((y[test, unit] - predicted) ** 2).sum(axis=1)
    return errors


def score_test(y, nuisance, target, blocks, signs):
    """Multivariate partial score with shared block wild-sign null draws."""
    design = np.c_[np.ones(len(y)), nuisance]
    joined = np.c_[target, y]
    residual = joined - design @ np.linalg.lstsq(design, joined, rcond=1e-9)[0]
    z, errors = residual[:, :target.shape[1]], residual[:, target.shape[1]:]
    left, singular, _ = np.linalg.svd(z, full_matrices=False)
    rank = np.sum(singular > max(1e-8, singular[0] * 1e-8))
    denominator = np.sum(errors ** 2)
    if rank == 0 or denominator < 1e-10:
        return 0., np.zeros(len(signs)), 1., np.zeros_like(y)
    orthogonal = left[:, :rank]
    score = orthogonal.T @ errors
    observed = np.sum(score ** 2) / denominator
    block_scores = np.stack([orthogonal[blocks == b].T @ errors[blocks == b] for b in np.unique(blocks)])
    null_scores = signs @ block_scores.reshape(len(block_scores), -1)
    null = (null_scores ** 2).sum(axis=1) / denominator
    p = (1 + np.count_nonzero(null >= observed - 1e-14)) / (len(null) + 1)
    return observed, null, p, errors


def associations(behavior, activity, shapes, chosen, value, units, cv_errors, cfg, seed):
    rng = np.random.default_rng(seed)
    n_units = len(units)
    y = shapes.reshape(len(shapes), n_units, cfg.temporal_coefficients)
    blocks = chosen.source_trial_row.to_numpy() // cfg.inference_block_trials
    block_design = pd.get_dummies(blocks, drop_first=True).to_numpy(float)
    expectation, updating = groups(value, chosen.rewarded.to_numpy(), chosen.target_switch.to_numpy())
    signs = rng.choice([-1., 1.], size=(cfg.signflip_repeats, len(np.unique(blocks))))
    results, nulls, residuals = [], {'expectation': [], 'next_switch': [], 'observed_next_switch': []}, {}
    for j, unit in enumerate(units.itertuples()):
        base = np.c_[behavior, activity[:, [j, j + n_units]], block_design]
        for name, nuisance, target, level, added in [
                ('expectation', base, expectation, 0, 1),
                ('next_switch', np.c_[base, expectation], updating, 1, 2),
                ('observed_next_switch', base, updating[:, :2], 0, 3)]:
            observed, null, p, residual = score_test(y[:, j], nuisance, target, blocks, signs)
            baseline_error = cv_errors[:, j, level].sum()
            gain = (baseline_error - cv_errors[:, j, added].sum()) / max(baseline_error, 1e-10)
            results.append(dict(unit_index=unit.unit_index, animal=unit.animal, recording_file=unit.recording_file,
                label=unit.label, region=unit.ccf_acronym, association=name,
                partial_r2=observed, null_mean_partial_r2=null.mean(), block_sign_p=p,
                heldout_error_reduction=gain, trials=len(chosen)))
            nulls[name].append(null)
            residuals[(unit.unit_index, name)] = residual
    return pd.DataFrame(results), {key: np.mean(value, axis=0) for key, value in nulls.items()}, residuals
