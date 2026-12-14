"""Frozen Q learning with a separate choice-persistence term and history baselines."""
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


PARAMETERS = ['alpha_reward', 'alpha_omission', 'unchosen_retention',
              'inverse_temperature', 'right_bias', 'choice_stickiness']


@njit
def trajectory(parameters, choices, rewards, usable, initial_value):
    values = np.full(2, initial_value)
    previous = 0.
    result = np.zeros((len(choices), 6))
    for i in range(len(choices)):
        logit = parameters[3]*(values[1]-values[0])+parameters[4]+parameters[5]*previous
        result[i, :2] = values
        result[i, 2] = np.exp(-np.logaddexp(0., -logit))
        result[i, 3] = np.nan
        if usable[i] and (choices[i] == 0 or choices[i] == 1):
            side = int(choices[i])
            error = rewards[i]-values[side]
            result[i, 3] = error
            alpha = parameters[0] if rewards[i] else parameters[1]
            values[side] += alpha*error
            values[1-side] *= parameters[2]
            previous = 2*side-1
        elif not usable[i]:
            # Unknown/ambiguous outcomes break the usable history. Nonresponses
            # with valid task records hold the preceding values unchanged.
            values[:] = initial_value
            previous = 0.
        result[i, 4:] = values
    return result


@njit
def negative_log_likelihood(parameters, choices, rewards, usable, fit_mask, initial_value):
    values = trajectory(parameters, choices, rewards, usable, initial_value)
    loss = 0.
    for i in range(len(choices)):
        if fit_mask[i]:
            p = min(max(values[i, 2], 1e-12), 1-1e-12)
            loss -= choices[i]*np.log(p)+(1-choices[i])*np.log1p(-p)
    return loss


def history_features(trials, lags):
    side = trials.animal_response.map({0: -1., 1: 1., 2: 0.}).fillna(0)
    reward = trials.rewarded.where(trials.animal_response.isin([0, 1]), 0).clip(lower=0)
    columns = {}
    for lag in range(1, int(lags)+1):
        columns[f'choice_lag{lag}'] = side.shift(lag).fillna(0)
        columns[f'reward_lag{lag}'] = reward.shift(lag).fillna(0)
        columns[f'choice_reward_lag{lag}'] = (side*reward).shift(lag).fillna(0)
    return pd.DataFrame(columns, index=trials.index)


def logistic_predict(x, y, train, test, c):
    if len(np.unique(y[train])) < 2:
        return np.full(len(test), (y[train].sum()+1)/(len(train)+2))
    scaler = StandardScaler().fit(x[train])
    model = LogisticRegression(C=float(c), solver='lbfgs', max_iter=1000, tol=1e-7)
    model.fit(scaler.transform(x[train]), y[train])
    if model.n_iter_[0] >= 1000:
        raise RuntimeError('Logistic fit did not converge')
    return model.predict_proba(scaler.transform(x[test]))[:, 1]


def log_losses(y, probability):
    p = np.clip(probability, 1e-12, 1-1e-12)
    return -y*np.log(p)-(1-y)*np.log1p(-p)


def fit_behavior(trials, cfg, seed):
    trials = trials.copy()
    choices = trials.animal_response.to_numpy(float)
    rewards = trials.rewarded.to_numpy(float)
    usable = trials.usable.to_numpy(bool)
    cutoff = int(len(trials)*float(cfg.behavior_training_fraction))
    mask = usable & np.isin(choices, [0, 1])
    fit_mask = mask & (np.arange(len(trials)) < cutoff)
    test_mask = mask & (np.arange(len(trials)) >= cutoff)
    if fit_mask.sum() < 40 or len(np.unique(choices[fit_mask])) < 2 or test_mask.sum() < cfg.minimum_trials:
        raise ValueError('Insufficient usable choices for independent behavior/neural partitions')
    bounds = [(0.001, .999), (.001, .999), (.001, .999), (.01, 50.), (-8., 8.), (-8., 8.)]
    rng = np.random.default_rng(seed)
    starts = [np.array([.3, .3, .95, 3., 0., 1.])]
    for _ in range(int(cfg.behavior_starts)-1):
        starts.append(np.r_[rng.uniform(.05, .95, 2), rng.uniform(.5, .99),
                            rng.uniform(1, 10), rng.normal(), rng.uniform(0, 3)])
    fits = []
    # Only the early segment is passed to the optimizer.
    for start in starts:
        fit = minimize(negative_log_likelihood, start,
                       args=(choices[:cutoff], rewards[:cutoff], usable[:cutoff], fit_mask[:cutoff], float(cfg.initial_value)),
                       method='L-BFGS-B', bounds=bounds, options={'maxiter': int(cfg.behavior_iterations), 'ftol': 1e-10})
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise RuntimeError('No Q-learning fit converged')
    best = min(fits, key=lambda f: f.fun)
    values = trajectory(best.x, choices, rewards, usable, float(cfg.initial_value))
    trials[['q_left', 'q_right', 'q_p_right', 'rpe', 'updated_q_left', 'updated_q_right']] = values
    safe_choice = np.where(np.isin(choices, [0, 1]), choices, 0).astype(int)
    trials['q_chosen'] = np.where(mask, values[np.arange(len(trials)), safe_choice], np.nan)
    trials['q_unchosen'] = np.where(mask, values[np.arange(len(trials)), 1-safe_choice], np.nan)
    trials['behavior_train'] = fit_mask
    trials['behavior_test'] = test_mask
    trials['neural_partition'] = np.arange(len(trials)) >= cutoff
    history = history_features(trials, cfg.history_lags)
    trials = pd.concat([trials, history], axis=1)
    train, test = np.flatnonzero(fit_mask), np.flatnonzero(test_mask)
    bias = (choices[train].sum()+1)/(len(train)+2)
    previous = trials.animal_response.shift(1).to_numpy()
    previous_p = np.full(len(trials), bias)
    for side in [0, 1, 2]:
        selected = fit_mask & (previous == side)
        previous_p[previous == side] = (choices[selected].sum()+1)/(selected.sum()+2)
    history_p = logistic_predict(history.to_numpy(), choices, train, test, .1)
    predictions = {'q_sticky': values[test, 2], 'side_bias': np.full(len(test), bias),
                   'previous_choice': previous_p[test], 'five_trial_history': history_p}
    row = dict(zip(PARAMETERS, best.x))
    row.update(training_trials=len(train), heldout_trials=len(test), training_cutoff_index=cutoff,
               converged_starts=len(fits), training_nll=best.fun,
               boundary_parameters=';'.join(name for name, val, bound in zip(PARAMETERS, best.x, bounds)
                                             if min(val-bound[0], bound[1]-val) < .001*(bound[1]-bound[0])),
               heldout_q_chosen_sd=trials.loc[test_mask, 'q_chosen'].std())
    for name, probability in predictions.items():
        row[name+'_log_loss'] = log_losses(choices[test], probability).mean()
        row[name+'_accuracy'] = ((probability >= .5) == choices[test]).mean()
        trials[name+'_heldout_probability'] = np.nan
        trials.loc[test, name+'_heldout_probability'] = probability
    row['q_beats_previous_choice'] = row['q_sticky_log_loss'] < row['previous_choice_log_loss']
    row['q_beats_history'] = row['q_sticky_log_loss'] < row['five_trial_history_log_loss']
    return trials, row
