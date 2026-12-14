"""Official Allen GLM-HMM and generative fits, with explicit local control models."""
from functools import lru_cache
import jax
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import expit
from aind_dynamic_foraging_models.glm_hmm import (
    GLMHMM, Prior, build_inputs, make_buckets, fit_with_restarts, predictive_log_probs,
    state_posteriors,
)
from aind_dynamic_foraging_models.generative_model import ForagerQLearning, ForagerLossCounting
from src.experiments.responses.foraging_strategy_data import sequences


@lru_cache(None)
def hmm_model(states, lags):
    # Reuse model identity so JAX reuses compiled inference functions across folds.
    return GLMHMM(states, lags, 'hurdle')


def fit_hmms(data, cfg, seed, state_counts=None):
    buckets = make_buckets(data, cfg.history_lags)
    prior = Prior(sigma=cfg.weight_prior_sigma, alpha=cfg.transition_prior_alpha)
    fitted, diagnostics = {}, []
    for states in state_counts or cfg.states:
        model = hmm_model(states, cfg.history_lags)
        initial = {} if states == 1 else {
            key: np.asarray(value)[0] for key, value in fitted[1].params.emissions._asdict().items()}
        best, starts = fit_with_restarts(model, buckets, jax.random.PRNGKey(seed + states),
            num_restarts=1 if states == 1 else cfg.hmm_restarts, prior=prior,
            max_iters=cfg.hmm_max_iters, tol=cfg.hmm_tolerance, **initial)
        if not best.converged:
            # Continue the best solution, preserving the exact native EM objective.
            best, extension = fit_with_restarts(model, buckets, jax.random.PRNGKey(seed),
                num_restarts=1, noise_scale=0., prior=prior, max_iters=cfg.hmm_max_iters * 3,
                tol=cfg.hmm_tolerance, initial_probs=best.params.initial.probs,
                transition_matrix=best.params.transitions.transition_matrix,
                **best.params.emissions._asdict())
            starts += extension
        if not best.converged:
            raise RuntimeError(f'GLM-HMM K={states} did not converge')
        fitted[states] = best
        diagnostics.append(dict(model=f'hmm_{states}', converged=best.converged,
                                objective=float(best.log_joint[-1]),
                                iterations=len(best.log_joint),
                                successful_starts=sum(result.converged for result in starts)))
    return fitted, diagnostics


def hmm_predict(fitted, table, cfg, posteriors=False, evaluation_mask=None):
    data, runs = sequences(table, evaluation_mask)
    buckets = make_buckets(data, cfg.history_lags)
    output, states = {}, {}
    for count, fit in fitted.items():
        model = hmm_model(count, cfg.history_lags)
        probabilities = predictive_log_probs(model, fit.params, buckets)
        output[count] = np.full((len(table), 3), np.nan)
        for i, indices in enumerate(runs):
            output[count][indices] = np.exp(probabilities[i])
        if posteriors:
            posterior = state_posteriors(model, fit.params, buckets)
            predicted = np.empty((len(table), count))
            filtered = np.empty_like(predicted)
            for i, indices in enumerate(runs):
                filtered[indices] = posterior[i]['filtered']
                predicted[indices[0]] = np.asarray(fit.params.initial.probs)
                predicted[indices[1:]] = (posterior[i]['filtered'][:-1]
                                          @ np.asarray(fit.params.transitions.transition_matrix))
            states[count] = (predicted, filtered)
    return output, states


def histories(table, mask, lags):
    data, runs = sequences(table, mask)
    design = np.zeros((len(table), 4 * lags + 2))
    for (choice, reward), indices in zip(data, runs):
        design[indices] = build_inputs(choice, reward, lags)
    return design


def control_design(table, history, cfg, kind):
    lags = cfg.history_lags
    # A separate recording intercept prevents differences between sessions from
    # masquerading as within-session strategy changes.
    session = np.column_stack([table.recording_file.eq(name) for name in table.recording_file.unique()])
    side = history[:, :2 * lags]
    engage = history[:, 2 * lags:4 * lags]
    if kind == 'persistence':
        side = side[:, :lags] + side[:, lags:]
    if kind == 'drift':
        knots = np.r_[np.zeros(4), cfg.drift_knots, np.ones(4)]
        smooth = BSpline.design_matrix(table.progress.to_numpy(), knots, 3).toarray()[:, 1:]
        session = np.concatenate([session[:, i, None] * np.c_[np.ones(len(table)), smooth]
                                  for i in range(session.shape[1])], axis=1)
        # Allow reward sensitivity and persistence to drift, as well as side bias
        # and response probability. This is a local continuous-drift control.
        time = (table.progress.to_numpy() - .5)[:, None]
        side = np.c_[side, side * time]
        engage = np.c_[engage, engage * time]
    return np.c_[side, session], np.c_[engage, session]


def logistic_fit(design, target, sigma):
    def objective(weights):
        logits = design @ weights
        value = (np.logaddexp(0, logits) - target * logits).sum() + .5 * (weights @ weights) / sigma ** 2
        gradient = design.T @ (expit(logits) - target) + weights / sigma ** 2
        return value, gradient
    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 2000, 'ftol': 1e-11, 'gtol': 1e-7})
    if not result.success:
        raise RuntimeError(f'Control GLM failed: {result.message}')
    return result.x


def fit_controls(table, train, cfg, evaluation_mask=None):
    train_history = histories(table, train, cfg.history_lags)
    test_history = histories(table, evaluation_mask, cfg.history_lags)
    target = table.choice.to_numpy()
    responded = target < 2
    output = {}
    for kind in ['persistence', 'session_glm', 'drift']:
        fit_side, fit_engage = control_design(table, train_history, cfg, kind)
        test_side, test_engage = control_design(table, test_history, cfg, kind)
        side = logistic_fit(fit_side[train & responded], target[train & responded], cfg.weight_prior_sigma)
        engage = logistic_fit(fit_engage[train], responded[train], cfg.weight_prior_sigma)
        p_side, p_engage = expit(test_side @ side), expit(test_engage @ engage)
        output[kind] = np.c_[p_engage * (1 - p_side), p_engage * p_side, 1 - p_engage]
    return output


def make_agent(kind, seed):
    if kind == 'q_learning':
        return ForagerQLearning(number_of_learning_rate=2, number_of_forget_rate=1,
                                choice_kernel='one_step', seed=seed)
    if kind == 'loss_counting':
        return ForagerLossCounting(seed=seed)
    raise ValueError(kind)


def agent_probabilities(agent, data):
    output = []
    for choice, reward in data:
        responded = choice < 2
        # A dummy final action exposes the next pre-action probability. Ignored
        # trials pause native binary-agent learning; they are never omissions.
        agent.perform_closed_loop(np.r_[choice[responded], 0], np.r_[reward[responded], 0])
        position = np.cumsum(responded) - responded
        output.append(agent.choice_prob.T[position].copy())
    return output


def fit_agents(data, table, response_probability, cfg, seed):
    responded_data = [(c[c < 2], r[c < 2]) for c, r in data if np.any(c < 2)]
    evaluation, runs = sequences(table)
    output, diagnostics = {}, []
    for kind in ['q_learning', 'loss_counting']:
        agent = make_agent(kind, seed)
        fit, _ = agent.fit([c for c, _ in responded_data], [r for _, r in responded_data],
            DE_kwargs=dict(workers=1, maxiter=cfg.generative_max_iters,
                           popsize=cfg.generative_population, tol=cfg.generative_tolerance, seed=seed))
        if not fit.success:
            fit, _ = agent.fit([c for c, _ in responded_data], [r for _, r in responded_data],
                DE_kwargs=dict(workers=1, maxiter=cfg.generative_max_iters * 3,
                               popsize=cfg.generative_population, tol=cfg.generative_tolerance, seed=seed + 1))
        if not fit.success:
            raise RuntimeError(f'{kind} optimization did not converge: {fit.message}')
        probability = np.empty((len(table), 2))
        for indices, values in zip(runs, agent_probabilities(agent, evaluation)):
            probability[indices] = values
        response = response_probability[:, None]
        output[kind] = np.c_[response * probability, 1 - response]
        diagnostics.append(dict(model=kind, converged=bool(fit.success), objective=float(fit.fun),
                                evaluations=int(fit.nfev), **agent.params.model_dump()))
    return output, diagnostics


def losses(probabilities, choice):
    p = np.clip(probabilities, 1e-12, 1)
    responded = choice < 2
    joint = -np.log(p[np.arange(len(choice)), choice])
    response = np.where(responded, -np.log(p[:, :2].sum(axis=1)), -np.log(p[:, 2]))
    side = np.where(responded, joint - response, np.nan)
    return joint, response, side
