"""Blocked held-out neural encoding and single-unit next-choice prediction."""
import numpy as np
import pandas as pd

from src.experiments.tuning.value_learning_behavior import logistic_predict, log_losses


def blocked_splits(stored, cfg):
    stored = np.asarray(stored)
    for fold in range(int(cfg.folds)):
        test = np.flatnonzero((stored//int(cfg.block_trials)) % int(cfg.folds) == fold)
        if not len(test):
            raise ValueError('Empty held-out fold')
        distance = abs(stored[:, None]-stored[test][None, :]).min(axis=1)
        train = np.flatnonzero(distance > int(cfg.purge_trials))
        if len(train) < 35:
            raise ValueError('Insufficient training trials after purging')
        yield train, test


def ridge_prediction(x, y, train, test, penalty):
    mean, scale = x[train].mean(0), x[train].std(0)
    mean[0], scale[0] = 0., 1.
    scale[scale < 1e-10] = 1.
    z = (x-mean)/scale
    regularizer = np.eye(x.shape[1])*float(penalty)
    regularizer[0, 0] = 0.
    coef = np.linalg.solve(z[train].T@z[train]+regularizer, z[train].T@y[train])
    return z[test]@coef


def encoding_predictions(designs, response, splits, cfg):
    predictions = {name: np.full_like(response, np.nan) for name in designs}
    for train, test in splits:
        for name, x in designs.items():
            predictions[name][test] = ridge_prediction(x, response, train, test, cfg.ridge_penalty)
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Missing held-out predictions')
    return predictions


def omnibus_test(response, base, extra, blocks, cfg, rng):
    """HC2 cluster wild score test for all added predictors and time bins."""
    if extra.ndim == 1:
        extra = extra[:, None]
    residual = response-base@np.linalg.lstsq(base, response, rcond=None)[0]
    x = extra-base@np.linalg.lstsq(base, extra, rcond=None)[0]
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    rank = np.count_nonzero(singular > max(singular.max(initial=0)*1e-8, 1e-7))
    energy = np.sum(residual**2)
    if not rank or energy < 1e-10 or len(response)-np.linalg.matrix_rank(base) < 20:
        return np.nan, np.nan
    u = u[:, :rank]
    score = u.T@residual
    observed = np.sum(score**2)
    leverage = np.sum(base*np.linalg.pinv(base).T, axis=1)
    contributions = (u[:, :, None]*residual[:, None, :]/
                     np.sqrt(np.maximum(1-leverage[:, None, None], .05))).reshape(len(response), -1)
    unique, inverse = np.unique(blocks, return_inverse=True)
    clusters = np.zeros((len(unique), contributions.shape[1]))
    np.add.at(clusters, inverse, contributions)
    if len(unique) < 10:
        return np.nan, np.nan
    exceed = 0
    for start in range(0, int(cfg.null_samples), 2000):
        size = min(2000, int(cfg.null_samples)-start)
        null = rng.choice([-1., 1.], size=(size, len(unique)))@clusters
        exceed += np.count_nonzero(np.sum(null**2, axis=1) >= observed)
    return observed/energy, (exceed+1)/(int(cfg.null_samples)+1)


def gain_test(difference, blocks, cfg, rng):
    """One-sided block sign-flip diagnostic for held-out loss improvement."""
    unique, inverse = np.unique(blocks, return_inverse=True)
    totals = np.bincount(inverse, weights=difference)
    if len(unique) < 10:
        return np.nan
    observed = totals.sum()
    exceed = 0
    for start in range(0, int(cfg.null_samples), 2000):
        size = min(2000, int(cfg.null_samples)-start)
        null = rng.choice([-1., 1.], size=(size, len(unique)))@totals
        exceed += np.count_nonzero(null >= observed)
    return (exceed+1)/(int(cfg.null_samples)+1)


def common_design(trials):
    time = trials.onset_s.to_numpy()
    time = (time-time.mean())/max(time.std(), 1.)
    side = 2*trials.animal_response.to_numpy()-1
    history = trials[['choice_lag1', 'reward_lag1']].to_numpy()
    recent = np.column_stack([trials[[f'choice_lag{i}' for i in range(1, 6)]].mean(axis=1),
                               trials[[f'reward_lag{i}' for i in range(1, 6)]].mean(axis=1)])
    return np.column_stack([np.ones(len(trials)), time, time**2, time**3,
                            np.log1p(trials.reaction_s), history, recent]), side


def analyze_encoding(trials, units, arrays, cfg, rng):
    rows, coefficients, predictions_saved = [], [], {}
    base, side = common_design(trials)
    q = trials.q_chosen.to_numpy()
    unchosen = trials.q_unchosen.to_numpy()
    reward = trials.rewarded.to_numpy()
    stored = trials.stored_trial_index.to_numpy()
    blocks = stored//int(cfg.block_trials)
    splits = list(blocked_splits(stored, cfg))
    pre_behavior = arrays['pre_behavior']
    post_behavior = arrays['post_behavior']
    observed_duration = (cfg.pre_window_s[1]-cfg.pre_window_s[0] +
                         cfg.post_window_s[1]-cfg.post_window_s[0])
    eligible = (arrays['pre_counts'].sum((0, 2))+arrays['post_counts'].sum((0, 2)))/len(trials)/observed_duration
    for i, unit in enumerate(units.itertuples()):
        if eligible[i] < cfg.minimum_mean_rate_hz:
            continue
        pre = np.sqrt(arrays['pre_counts'][:, i].astype(float))
        post = np.sqrt(arrays['post_counts'][:, i].astype(float))
        baseline = np.sqrt(arrays['baseline_counts'][:, i].astype(float))
        pre_control = np.column_stack([base, pre_behavior, baseline, unchosen])
        pre_designs = {
            'no_action': np.column_stack([pre_control, q]),
            'no_value': np.column_stack([pre_control, side]),
            'full': np.column_stack([pre_control, side, q]),
        }
        post_control = np.column_stack([base, side, post_behavior, baseline, pre.mean(1)])
        outcome_terms = np.column_stack([reward, side*reward])
        expectation_terms = np.column_stack([q, side*q, reward*q, side*reward*q])
        post_designs = {
            'control': post_control,
            'outcome': np.column_stack([post_control, outcome_terms]),
            'rpe': np.column_stack([post_control, reward-q, side*(reward-q)]),
            'unrestricted': np.column_stack([post_control, outcome_terms, q, side*q]),
            'interaction': np.column_stack([post_control, outcome_terms, expectation_terms]),
        }
        pre_predictions = encoding_predictions(pre_designs, pre, splits, cfg)
        post_predictions = encoding_predictions(post_designs, post, splits, cfg)
        tests = [
            ('pre_action', pre, pre_designs['no_action'], side, pre_predictions['no_action'], pre_predictions['full']),
            ('pre_value', pre, pre_designs['no_value'], q, pre_predictions['no_value'], pre_predictions['full']),
            ('post_outcome', post, post_control, outcome_terms, post_predictions['control'], post_predictions['outcome']),
            ('post_expectation', post, post_designs['outcome'], expectation_terms,
             post_predictions['outcome'], post_predictions['interaction']),
        ]
        for name, y, nuisance, extra, p0, p1 in tests:
            partial, p = omnibus_test(y, nuisance, extra, blocks, cfg, rng)
            base_sse = np.sum((y-p0)**2)
            gain = 1-np.sum((y-p1)**2)/base_sse if base_sse > 0 else np.nan
            rows.append(dict(unit_id=unit.id, global_unit_id=unit.global_unit_id, region=unit.ccf_acronym,
                             test=name, trials=len(trials), partial_r2=partial, p_value=p, cv_gain=gain))
        coefficient = np.linalg.lstsq(post_designs['interaction'], post, rcond=None)[0][-6:]
        reward_coef, side_reward_coef, q_coef, side_q_coef, interaction_coef, side_interaction_coef = coefficient
        mean_reward = (reward_coef+.5*interaction_coef).mean()
        omission_slope, reward_slope = q_coef.mean(), (q_coef+interaction_coef).mean()
        outcome_error = np.sum((post-post_predictions['outcome'])**2)
        rpe_error = np.sum((post-post_predictions['rpe'])**2)
        unrestricted_error = np.sum((post-post_predictions['unrestricted'])**2)
        directions_match = (mean_reward*omission_slope < 0) and (mean_reward*reward_slope < 0)
        for j in range(post.shape[1]):
            coefficients.append(dict(unit_id=unit.id, time_s=arrays['post_centers'][j],
                                     reward_coefficient=reward_coef[j], q_coefficient=q_coef[j],
                                     reward_q_interaction=interaction_coef[j], side_reward_coefficient=side_reward_coef[j],
                                     side_q_coefficient=side_q_coef[j], side_reward_q_interaction=side_interaction_coef[j]))
        rows.append(dict(unit_id=unit.id, global_unit_id=unit.global_unit_id, region=unit.ccf_acronym,
                         test='rpe_comparison', trials=len(trials),
                         cv_gain=1-rpe_error/outcome_error, p_value=np.nan,
                         unrestricted_gain_over_rpe=1-unrestricted_error/rpe_error,
                         outcome_contrast_at_q_half=mean_reward, omission_q_slope=omission_slope,
                         reward_q_slope=reward_slope, rpe_direction_consistent=directions_match))
        predictions_saved[str(unit.id)] = np.stack([post_predictions[k] for k in ['outcome', 'rpe', 'interaction']], axis=1)
    return pd.DataFrame(rows), pd.DataFrame(coefficients), predictions_saved


def analyze_next_choice(trials, units, arrays, cfg, rng):
    rows, predictions = [], []
    valid = trials.next_transition_eligible.to_numpy(bool)
    part = trials.loc[valid].reset_index(drop=True)
    if len(part) < cfg.minimum_next_transitions:
        return pd.DataFrame(), pd.DataFrame(), dict(status='insufficient_transitions', transitions=len(part))
    y = part.next_choice.to_numpy(int)
    switches = y != part.animal_response.to_numpy(int)
    inventory = dict(status='tested', transitions=len(part), switches=int(switches.sum()),
                     previous_choice_accuracy=1-switches.mean())
    if min(switches.sum(), (~switches).sum()) < cfg.minimum_next_switches or len(np.unique(y)) < 2:
        inventory['status'] = 'insufficient_switches_or_classes'
        return pd.DataFrame(), pd.DataFrame(), inventory
    common, side = common_design(part)
    history_names = [name for name in part if name.startswith(('choice_lag', 'reward_lag', 'choice_reward_lag'))]
    reward = part.rewarded.to_numpy()
    q_diff = (part.updated_q_right-part.updated_q_left).to_numpy()
    # Everything here is available before the next cue; no next-trial behavior.
    behavior = np.column_stack([common[:, 1:5], side, reward, side*reward, q_diff,
                                part[history_names].to_numpy(), arrays['next_behavior'][valid]])
    stored = part.stored_trial_index.to_numpy()
    blocks = stored//int(cfg.block_trials)
    splits = list(blocked_splits(stored, cfg))
    pure_history = np.full(len(part), np.nan)
    for train, test in splits:
        pure_history[test] = logistic_predict(behavior, y, train, test, cfg.logistic_c)
    inventory['history_log_loss'] = log_losses(y, pure_history).mean()
    inventory['history_accuracy'] = ((pure_history >= .5) == y).mean()
    for i, unit in enumerate(units.itertuples()):
        pre = np.sqrt(arrays['pre_counts'][valid, i].astype(float))
        post = np.sqrt(arrays['post_counts'][valid, i].astype(float))
        observed_duration = (cfg.pre_window_s[1]-cfg.pre_window_s[0] +
                             cfg.post_window_s[1]-cfg.post_window_s[0])
        if (arrays['pre_counts'][valid, i].sum()+arrays['post_counts'][valid, i].sum())/len(part)/observed_duration < cfg.minimum_mean_rate_hz:
            continue
        base = np.column_stack([behavior, pre])
        full = np.column_stack([base, post])
        p0, p1 = np.full(len(part), np.nan), np.full(len(part), np.nan)
        for train, test in splits:
            p0[test] = logistic_predict(base, y, train, test, cfg.logistic_c)
            p1[test] = logistic_predict(full, y, train, test, cfg.logistic_c)
        l0, l1 = log_losses(y, p0), log_losses(y, p1)
        delta = l0-l1
        p = gain_test(delta, blocks, cfg, rng)
        rows.append(dict(unit_id=unit.id, global_unit_id=unit.global_unit_id, region=unit.ccf_acronym,
                         test='next_choice', trials=len(part), switches=int(switches.sum()),
                         p_value=p, cv_gain=delta.mean(), baseline_log_loss=l0.mean(), full_log_loss=l1.mean(),
                         history_only_gain=(log_losses(y, pure_history)-l1).mean(),
                         switch_log_loss_gain=delta[switches].mean(), stay_log_loss_gain=delta[~switches].mean(),
                         baseline_accuracy=((p0 >= .5) == y).mean(), full_accuracy=((p1 >= .5) == y).mean()))
        predictions.extend(dict(unit_id=unit.id, stored_trial_index=int(index), next_choice=int(target),
                                switched=bool(switched), baseline_p_right=a, full_p_right=b,
                                log_loss_gain=d) for index, target, switched, a, b, d in
                           zip(stored, y, switches, p0, p1, delta))
    return pd.DataFrame(rows), pd.DataFrame(predictions), inventory
