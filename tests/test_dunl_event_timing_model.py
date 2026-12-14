import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.optimize import minimize

from src.experiments.responses.dunl_event_timing_model import (
    design, fit_poisson, predict, raised_cosines, log_likelihood, newton_refine,
)


def test_event_basis_support_and_causal_features():
    cfg = OmegaConf.load('src/configs/dunl_event_timing.yaml')
    times = np.linspace(-.5, 1, 31)
    values = raised_cosines(times, [-.25, 0, .2, .5])
    np.testing.assert_allclose(values.sum(axis=-1), ((times >= -.25) & (times <= .5)).astype(float), atol=1e-6)
    trials = pd.DataFrame(dict(animal_response=[0, 1], condition=['Reward', 'Omission'],
        choice_time=[.2, 10.3], outcome_time=[.2, 10.3], goCue_start_time=[0., 10.],
        chosen_reward_probability=[.5, .5]))
    pieces = design(trials, [[np.array([.4]), np.array([])],
                            [np.array([]), np.array([.6])]], times, cfg)
    assert not pieces['Outcome'][0, times < .2].any()
    assert not pieces['Licking'][0, times < .4].any()
    assert not pieces['Licking'][1, times < .6].any()
    assert pieces['Licking'][0, times >= .4].sum() > 0


def test_batched_poisson_matches_independent_reference():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(800, 3))
    x = np.column_stack([x, np.ones(len(x))])
    y = rng.poisson(np.exp(x[:, :3] @ np.array([[.4, -.5], [.1, .2], [-.3, .1]]) - 1))
    cfg = OmegaConf.load('src/configs/dunl_event_timing.yaml')
    alphas = np.array([.01, .1])
    fitted = fit_poisson(x, y, alphas, cfg, device='cpu')
    z = np.column_stack([np.ones(len(x)), (x[:, :3]-x[:, :3].mean(0))/x[:, :3].std(0)])
    for unit, alpha in enumerate(alphas):
        def objective(beta):
            eta = z @ beta
            loss = (np.exp(eta)-y[:, unit]*eta).mean()/y[:, unit].mean()+alpha/2*np.square(beta[1:]).sum()
            grad = z.T @ (np.exp(eta)-y[:, unit])/len(x)/y[:, unit].mean()
            grad[1:] += alpha*beta[1:]
            return loss, grad
        reference = minimize(objective, np.zeros(z.shape[1]), jac=True, method='BFGS', options={'gtol': 1e-9})
        np.testing.assert_allclose(predict(fitted, x)[:, unit], np.exp(z @ reference.x), rtol=.002, atol=.0001)


def test_heldout_likelihood_recovers_cue_and_response_timing():
    rng = np.random.default_rng(81)
    cfg = OmegaConf.load('src/configs/dunl_event_timing.yaml')
    n = 240
    rt = rng.uniform(.1, .65, n)
    cue = np.arange(n)*10.
    times = np.arange(-.475, 1, .05)
    trials = pd.DataFrame(dict(animal_response=rng.integers(2, size=n),
        condition=np.where(rng.integers(2, size=n), 'Reward', 'Omission'),
        choice_time=cue+rt, goCue_start_time=cue, chosen_reward_probability=np.full(n, .5)))
    pieces = design(trials, [], times, cfg, early=True)
    means = np.stack([.1+2*np.exp(-((times[None]-.15)/.06)**2)+np.zeros((n, 1)),
                     .1+2*np.exp(-((times[None]-rt[:, None]-.1)/.06)**2)], axis=-1)
    y = rng.poisson(means)
    scores = []
    for name in ['Cue', 'Response']:
        x = np.concatenate([pieces['Context'], pieces[name]], axis=-1)
        fitted = fit_poisson(x[:180].reshape(-1, x.shape[-1]), y[:180].reshape(-1, 2), np.full(2, .001), cfg, device='cpu')
        prediction = predict(fitted, x[180:].reshape(-1, x.shape[-1])).reshape(60, len(times), 2)
        scores.append(log_likelihood(y[180:], prediction).sum(axis=(0, 1)))
    gain = scores[1]-scores[0]
    assert gain[0] < -100 and gain[1] > 100


def test_exact_curvature_refinement_converges():
    rng = np.random.default_rng(99)
    x = np.column_stack([np.ones(500), rng.normal(size=(500, 4))])
    y = rng.poisson(np.exp(x@rng.normal(0, .3, size=(5, 3))))
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.float64)
    activity = yt.mean(0)
    alpha = torch.tensor([.001, .01, .1], dtype=torch.float64)
    beta = newton_refine(xt, yt, torch.zeros((5, 3), dtype=torch.float64), activity, alpha, 1e-7)
    grad = xt.T@(((xt@beta).exp()-yt)/activity)/len(x)
    grad[1:] += alpha*beta[1:]
    assert grad.abs().max() < 1e-7
