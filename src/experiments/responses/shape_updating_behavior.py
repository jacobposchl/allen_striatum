"""Finite-history value learning and reward-sensitive choice validation."""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from src.experiments.responses.shape_next_choice import loss


@njit
def value_features(parameters, choices, rewards, usable, indices, history, initial):
    """Return pre-outcome chosen value and post-outcome right-minus-left value."""
    result = np.zeros((len(indices), 2))
    for j in range(len(indices)):
        index = indices[j]
        q = np.full(2, initial)
        for i in range(max(0, index - history), index + 1):
            if i == index:
                result[j, 0] = q[int(choices[i])]
            if not usable[i]:
                q[:] = initial
            elif choices[i] == 0 or choices[i] == 1:
                side = int(choices[i])
                alpha = parameters[0] if rewards[i] == 1 else parameters[1]
                q[side] += alpha * (rewards[i] - q[side])
                q[1 - side] *= parameters[2]
        result[j, 1] = q[1] - q[0]
    return result


@njit
def value_objective(parameters, choices, rewards, usable, indices, design, target, history, initial, penalty):
    values = value_features(parameters, choices, rewards, usable, indices, history, initial)
    logits = design @ parameters[4:] + parameters[3] * values[:, 1]
    nll = np.sum(np.logaddexp(0., logits) - target * logits)
    # Common choice-history coefficients use the same penalty as both baselines.
    return nll + .5 * penalty * np.sum(parameters[5:] ** 2) + .005 * parameters[3] ** 2


def fit_logistic(design, target, penalty):
    def objective(weights):
        logits = design @ weights
        value = np.sum(np.logaddexp(0, logits) - target * logits) + .5 * penalty * np.sum(weights[1:] ** 2)
        grad = design.T @ (expit(logits) - target)
        grad[1:] += penalty * weights[1:]
        return value, grad
    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 1500, 'ftol': 1e-10})
    if not fit.success:
        raise RuntimeError(f'Behavior logistic fit failed: {fit.message}')
    return fit.x


def fit_value(choices, rewards, usable, indices, design, target, baseline, cfg, rng):
    bounds = [(0.001, .999)] * 3 + [(0., 30.)] + [(-12., 12.)] * design.shape[1]
    starts = [np.r_[.3, .3, .95, 2., baseline]]
    for _ in range(cfg.value_fit_starts - 1):
        starts.append(np.r_[rng.uniform(.05, .95, 2), rng.uniform(.5, .99), rng.uniform(.5, 5), baseline])
    fits = [minimize(value_objective, start, method='L-BFGS-B', bounds=bounds,
                     args=(choices, rewards, usable, indices, design, target,
                           cfg.value_history_trials, cfg.initial_value, cfg.behavior_l2),
                     options={'maxiter': 1000, 'ftol': 1e-9}) for start in starts]
    successful = [fit for fit in fits if fit.success and np.isfinite(fit.fun)]
    if not successful:
        raise RuntimeError('All value-learning optimization starts failed')
    best = min(successful, key=lambda fit: fit.fun)
    return best.x, len(successful)


def behavior_design(behavior):
    names = [f'choice_lag{lag}' for lag in range(6)] + ['progress', 'progress_squared']
    base = np.c_[np.ones(len(behavior)), behavior[names].to_numpy()]
    reward_names = [name for name in behavior if name.startswith(('reward_lag', 'choice_reward_lag'))]
    full = np.c_[base, behavior[reward_names].to_numpy()]
    return base, full, reward_names


def evaluate_fold(trials, chosen, behavior, train, test, cfg, rng):
    base, full, reward_names = behavior_design(behavior)
    target = chosen.target_right.to_numpy(float)
    choices = trials.animal_response.to_numpy(float)
    rewards = trials.rewarded.to_numpy(float)
    usable = trials.condition.isin(['Reward', 'Omission', 'No response']).to_numpy()
    # read_trials preserves row order; chosen references original source rows.
    indices = trials.set_index('source_trial_row').loc[chosen.source_trial_row, 'stored_trial_index'].to_numpy(int)
    choice_fit = fit_logistic(base[train], target[train], cfg.behavior_l2)
    reward_fit = fit_logistic(full[train], target[train], cfg.behavior_l2)
    parameters, successes = fit_value(choices, rewards, usable, indices[train], base[train],
                                      target[train], choice_fit, cfg, rng)
    values = value_features(parameters, choices, rewards, usable, indices,
                            cfg.value_history_trials, cfg.initial_value)
    probabilities = dict(choice_history=expit(base[test] @ choice_fit),
                         reward_history=expit(full[test] @ reward_fit),
                         value_model=expit(base[test] @ parameters[4:] + parameters[3] * values[test, 1]))
    contrasts = []
    current = chosen.animal_response.to_numpy(int)[test]
    for reward in [0, 1]:
        x = full[test].copy()
        x[:, base.shape[1] + reward_names.index('reward_lag0')] = reward
        x[:, base.shape[1] + reward_names.index('choice_reward_lag0')] = (2 * current - 1) * reward
        p = expit(x @ reward_fit)
        contrasts.append(np.where(current == 1, p, 1 - p))
    return probabilities, values[:, 0], contrasts[1] - contrasts[0], parameters, successes


def block_interval(values, rows, cfg, rng):
    groups = [values[rows // cfg.inference_block_trials == b] for b in np.unique(rows // cfg.inference_block_trials)]
    sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    draw = rng.integers(len(groups), size=(cfg.bootstrap_repeats, len(groups)))
    means = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    return float(np.mean(values)), *np.quantile(means, [.025, .975])


def reward_contrast(behavior, chosen, cfg):
    """Adjusted reward/stay association with trial-block sandwich uncertainty."""
    base, full, names = behavior_design(behavior)
    target = chosen.target_right.to_numpy(float)
    weights = fit_logistic(full, target, cfg.behavior_l2)
    predicted = expit(full @ weights)
    penalty = np.eye(full.shape[1]) * cfg.behavior_l2
    penalty[0, 0] = 0
    bread = np.linalg.pinv(full.T @ (predicted[:, None] * (1 - predicted[:, None]) * full) + penalty)
    blocks = chosen.source_trial_row.to_numpy() // cfg.inference_block_trials
    scores = full * (target - predicted)[:, None]
    clustered = np.stack([scores[blocks == block].sum(axis=0) for block in np.unique(blocks)])
    count = len(clustered)
    covariance = bread @ (clustered.T @ clustered) @ bread * count / (count - 1)
    sign = 2 * chosen.animal_response.to_numpy() - 1
    contrasts, gradients = [], []
    for reward in [0, 1]:
        x = full.copy()
        x[:, base.shape[1] + names.index('reward_lag0')] = reward
        x[:, base.shape[1] + names.index('choice_reward_lag0')] = sign * reward
        p = expit(x @ weights)
        contrasts.append(np.where(sign == 1, p, 1 - p))
        gradients.append(sign[:, None] * p[:, None] * (1 - p[:, None]) * x)
    estimate = (contrasts[1] - contrasts[0]).mean()
    gradient = (gradients[1] - gradients[0]).mean(axis=0)
    se = np.sqrt(max(gradient @ covariance @ gradient, 0))
    from scipy.stats import t
    width = t.ppf(.975, count - 1) * se
    return dict(reward_stay_contrast=estimate, reward_stay_low=estimate - width,
                reward_stay_high=estimate + width, reward_contrast_blocks=count)
