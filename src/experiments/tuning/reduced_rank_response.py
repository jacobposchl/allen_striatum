"""Condition-adjusted reduced-rank ridge regression of response curves."""
import numpy as np


def centered_statistics(x, y, condition, means=None):
    """Sufficient statistics; validation data use the training condition means."""
    if means is None:
        if any(not np.any(condition == c) for c in range(4)):
            raise ValueError('Every training split must contain all four conditions')
        means = (np.stack([x[condition == c].mean(0) for c in range(4)]),
                 np.stack([y[condition == c].mean(0) for c in range(4)]))
    a = x - means[0][condition]
    b = y - means[1][condition]
    return dict(gram=a.T @ a, cross=a.T @ b, energy=float(np.sum(b*b)), means=means)


def decompose(stats, fraction):
    """Exact minimizer of squared error + ridge penalty at every response rank.

    Ridge is scaled by mean input Gram eigenvalue. The output eigenvectors
    come from the augmented ridge fitted-response matrix, so truncation solves
    the penalized reduced-rank objective, rather than selecting embedding PCs.
    """
    gram, cross = stats['gram'], stats['cross']
    alpha = float(fraction * np.trace(gram) / len(gram))
    regularized = gram + alpha * np.eye(len(gram))
    coefficient = np.linalg.solve(regularized, cross)
    eigenvalues, vectors = np.linalg.eigh(cross.T @ coefficient)
    order = np.argsort(eigenvalues)[::-1]
    loadings = vectors[:, order]
    directions = coefficient @ loadings
    # Resolve arbitrary signs for readable temporal patterns; predictions unchanged.
    signs = np.sign(loadings[np.argmax(np.abs(loadings), axis=0), np.arange(len(loadings))])
    signs[signs == 0] = 1
    loadings *= signs
    directions *= signs
    return dict(directions=directions, loadings=loadings, means=stats['means'],
                alpha=alpha, fraction=float(fraction), eigenvalues=eigenvalues[order])


def coefficient_at_rank(model, rank):
    return model['directions'][:, :rank] @ model['loadings'][:, :rank].T


def error(stats, coefficient):
    return float(stats['energy'] - 2*np.sum(coefficient * stats['cross'])
                 + np.sum(coefficient * (stats['gram'] @ coefficient)))


def predict(model, x, condition, rank):
    return ((x-model['means'][0][condition]) @ coefficient_at_rank(model, rank)
            + model['means'][1][condition])


def trial_splits(trial_table, allowed, folds):
    """Chronological trial blocks, purging all overlapping neural support."""
    allowed = np.sort(np.asarray(allowed))
    for test in np.array_split(allowed, folds):
        low = trial_table.support_start_s.to_numpy()[test].min()
        high = trial_table.support_stop_s.to_numpy()[test].max()
        independent = ((trial_table.support_stop_s.to_numpy()[allowed] < low)
                       | (trial_table.support_start_s.to_numpy()[allowed] > high))
        train = allowed[independent]
        if not len(train) or not len(test):
            raise ValueError('Insufficient independent trials for blocked validation')
        yield train, test


def select_fraction(x, y, condition, trial_index, trials, allowed, cfg):
    losses = np.zeros(len(cfg.ridge_fractions))
    for train_trials, test_trials in trial_splits(trials, allowed, cfg.inner_folds):
        train = np.isin(trial_index, train_trials)
        test = np.isin(trial_index, test_trials)
        stats = centered_statistics(x[train], y[train], condition[train])
        validation = centered_statistics(x[test], y[test], condition[test], stats['means'])
        for j, fraction in enumerate(cfg.ridge_fractions):
            model = decompose(stats, fraction)
            losses[j] += error(validation, coefficient_at_rank(model, 3))
    return float(cfg.ridge_fractions[int(np.argmin(losses))])
