"""Nested blocked prediction, with lower-dimensional models available as fallbacks."""
import jax
import numpy as np
import pandas as pd
from aind_dynamic_foraging_models.glm_hmm import SessionBucket, Prior, fit_with_restarts, predictive_log_probs
from src.experiments.responses.foraging_strategy_models import hmm_model
from src.experiments.responses.shape_next_choice import blocked_splits, transformed_features, logistic, loss


def independent_trials(inputs, labels):
    """One-trial sequences with supplied causal histories, for a one-state GLM.

    Trailing padding allows compilation reuse. This is conditional transition
    fitting; there is no invented adjacency between selected training trials.
    """
    size = 1 << (len(labels) - 1).bit_length()
    x = np.zeros((size, 1, inputs.shape[1]))
    y = np.zeros((size, 1), dtype=np.int32)
    ids = np.full(size, -1)
    x[:len(labels), 0], y[:len(labels), 0], ids[:len(labels)] = inputs, labels, np.arange(len(labels))
    return [SessionBucket(y, x, ids)]


def toolkit_prediction(inputs, choices, train, test, cfg, seed):
    model = hmm_model(1, cfg.toolkit_history_lags)
    fit, _ = fit_with_restarts(model, independent_trials(inputs[train], choices[train]),
        jax.random.PRNGKey(seed), num_restarts=1,
        prior=Prior(sigma=cfg.toolkit_prior_sigma, alpha=1.1), max_iters=300, tol=1e-7)
    if not fit.converged:
        raise RuntimeError('Official toolkit conditional response model did not converge')
    # Dummy evaluation labels: a one-state emission prediction does not need
    # the current observed target. This also makes target leakage testable.
    predictions = predictive_log_probs(model, fit.params,
        independent_trials(inputs[test], np.zeros(len(test), dtype=int)))
    return np.array([np.exp(predictions[index][0, 2]) for index in range(len(test))])


def evaluate(data, cfg, seed):
    behavior = data['behavior'].to_numpy()
    activity, shapes = data['activity'], data['shapes']
    chosen = data['chosen']
    rows, y = chosen.source_trial_row.to_numpy(int), chosen.target_nonresponse.to_numpy(int)
    rng = np.random.default_rng(seed)
    candidates = [(model, dimension, c)
                  for model, dimension in [('behavior', 0), ('rate', 0)] + [('shape', d) for d in cfg.shape_dimensions]
                  for c in cfg.regularization_c]
    predictions, tuning = [], []
    for repeat in range(cfg.cv_repeats):
        for fold, (train, test) in enumerate(blocked_splits(rows, cfg.outer_folds,
                cfg.cv_block_trials, cfg.history_lags + 1, rng)):
            scores = {key: [] for key in candidates}
            for inner_train, inner_test in blocked_splits(rows[train], cfg.inner_folds,
                    cfg.cv_block_trials, cfg.history_lags + 1, rng):
                fit, validation = train[inner_train], train[inner_test]
                if len(fit) < 20:
                    raise ValueError('Insufficient training transitions after history purging')
                features = transformed_features(behavior, activity, shapes, fit, validation,
                                                cfg.shape_dimensions, seed)
                for key in candidates:
                    a, b = features[key[:2]]
                    scores[key].extend(loss(y[validation], logistic(a, y[fit], b, key[2])))
            allowed = dict(behavior=['behavior'], rate=['behavior', 'rate'], shape=['behavior', 'rate', 'shape'])
            best = {name: min([key for key in candidates if key[0] in families],
                             key=lambda key: np.mean(scores[key])) for name, families in allowed.items()}
            features = transformed_features(behavior, activity, shapes, train, test, cfg.shape_dimensions, seed)
            probabilities = dict(constant=np.full(len(test), (y[train].sum() + 1) / (len(train) + 2)),
                toolkit=toolkit_prediction(data['native_inputs'], chosen.target_choice.to_numpy(int),
                                          train, test, cfg, seed + repeat * 100 + fold))
            for name, key in best.items():
                a, b = features[key[:2]]
                probabilities[name] = logistic(a, y[train], b, key[2])
                tuning.append(dict(repeat=repeat, fold=fold, model=name, selected_features=key[0],
                    dimensions=key[1], c=key[2], inner_loss=np.mean(scores[key]),
                    train_trials=len(train), train_onsets=int(y[train].sum()),
                    test_trials=len(test), test_onsets=int(y[test].sum())))
            for index, row in enumerate(test):
                predictions.append(dict(index=int(row), source_trial_row=int(rows[row]), repeat=repeat, fold=fold,
                    target_nonresponse=int(y[row]), **{name: p[index] for name, p in probabilities.items()}))
    result = pd.DataFrame(predictions)
    expected = np.full(len(y), cfg.cv_repeats)
    np.testing.assert_array_equal(result.groupby('index').size().reindex(np.arange(len(y))).to_numpy(), expected)
    return result, pd.DataFrame(tuning)
