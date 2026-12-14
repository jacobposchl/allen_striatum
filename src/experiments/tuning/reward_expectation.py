"""Paper-based Q-learning, adapted from allen_locus_coeruleus/data/behavior_model.

Su et al., doi:10.1038/s41586-026-11026-0. Uses the paper's learning dynamics
with session-level maximum likelihood rather than hierarchical Bayesian fitting.
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize


PARAMETERS = ["alpha_reward", "alpha_omission", "unchosen_retention", "inverse_temperature", "right_bias"]


@njit
def q_learning_trajectory(parameters, choices, rewards, initial_value=0.):
    """Return pre-outcome left/right Q, right-choice probability, and chosen RPE."""
    alpha_reward, alpha_omission, retention, beta, bias = parameters
    values = np.full(2, initial_value)
    result = np.empty((len(choices), 4))
    for trial in range(len(choices)):
        choice = choices[trial]
        logit = beta * (values[1] - values[0]) + bias
        probability = np.exp(-np.logaddexp(0., -logit))
        error = rewards[trial] - values[choice]
        result[trial] = values[0], values[1], probability, error
        alpha = alpha_reward if rewards[trial] == 1 else alpha_omission
        values[choice] += alpha * error
        values[1 - choice] *= retention
    return result


@njit
def choice_nll(parameters, choices, rewards, likelihood_mask, initial_value=0.):
    values = q_learning_trajectory(parameters, choices, rewards, initial_value)
    logits = parameters[3] * (values[:, 1] - values[:, 0]) + parameters[4]
    return np.sum((np.logaddexp(0., logits) - choices * logits)[likelihood_mask])


def fit_q_learning(choices, rewards, likelihood_mask, settings, seed=0):
    """Multistart bounded MLE; only choices and observed rewards inform the fit."""
    choices, rewards = np.asarray(choices, int), np.asarray(rewards, float)
    likelihood_mask = np.asarray(likelihood_mask, bool)
    if (choices.ndim != 1 or choices.shape != rewards.shape or choices.shape != likelihood_mask.shape
            or not np.isin(choices, [0, 1]).all() or not np.isin(rewards, [0, 1]).all()
            or likelihood_mask.sum() < 20 or len(np.unique(choices[likelihood_mask])) != 2):
        raise ValueError("Require aligned binary choices/rewards and at least 20 fitted trials with both choices")
    bounds = np.asarray([settings.bounds[name] for name in PARAMETERS], float)
    if bounds.shape != (5, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid behavioral parameter bounds")
    rng = np.random.default_rng(seed)
    p_right = np.clip(choices[likelihood_mask].mean(), .001, .999)
    bias = float(np.log(p_right / (1 - p_right)))
    starts = [np.array([.3, .3, .9, 3., bias])]
    for _ in range(int(settings.n_starts) - 1):
        starts.append(np.r_[rng.uniform(.05, .95, 3), np.exp(rng.uniform(np.log(.5), np.log(20))),
                            bias + rng.normal()])
    fits = []
    for start in starts:
        fit = minimize(choice_nll, np.clip(start, bounds[:, 0], bounds[:, 1]),
                       args=(choices, rewards, likelihood_mask, float(settings.initial_value)),
                       method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": int(settings.max_iterations), "ftol": 1e-11, "gtol": 1e-6})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError("No behavioral optimizer start converged")
    best = min(fits, key=lambda fit: fit.fun)
    boundary = np.minimum(best.x - bounds[:, 0], bounds[:, 1] - best.x) < 1e-4 * (bounds[:, 1] - bounds[:, 0])
    diagnostics = dict(zip(PARAMETERS, best.x))
    diagnostics.update(nll=float(best.fun), n_likelihood_trials=int(likelihood_mask.sum()),
                       n_converged_starts=len(fits), n_starts_near_best=int(sum(f.fun - best.fun < 1e-3 for f in fits)),
                       boundary_parameters=";".join(np.asarray(PARAMETERS)[boundary]))
    return best.x, diagnostics
