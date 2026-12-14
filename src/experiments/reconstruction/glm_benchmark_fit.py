"""Vectorized, independently regularized Poisson GLMs with a log link."""
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def fit_predict(design, baseline, basis, counts, hidden, eval_design, eval_baseline, ridge, cfg, *, polish=False):
    """Fit neuron-specific coefficients; only hidden training bins enter likelihood."""
    mean = design.mean((0, 1))
    std = design.std((0, 1))
    keep = std > 1e-5
    std = np.maximum(std, cfg.design_scale_floor)
    x = ((design[..., keep] - mean[keep]) / std[keep]).reshape(-1, keep.sum())
    evaluation = ((eval_design[..., keep] - mean[keep]) / std[keep]).reshape(-1, keep.sum())
    base_mean = np.log1p(baseline).mean(0)
    base_std = np.maximum(np.log1p(baseline).std(0), cfg.baseline_scale_floor)
    base = (np.log1p(baseline) - base_mean) / base_std
    eval_base = (np.log1p(eval_baseline) - base_mean) / base_std
    # Flatten trial/time; columns are independently fitted neurons.
    y = counts.transpose(0, 2, 1).reshape(-1, counts.shape[1])
    mask = hidden.transpose(0, 2, 1).reshape(y.shape)
    device = cfg.device
    tensors = [torch.as_tensor(a, dtype=torch.float64, device=device) for a in (x, y, mask, base, basis)]
    X, Y, M, B, temporal = tensors
    exposure = M.sum(0)
    average = (Y * M).sum(0) / exposure
    normalization = average.clamp_min(.1)
    weights = torch.zeros((X.shape[1], Y.shape[1]), device=device, dtype=torch.float64, requires_grad=True)
    baseline_weights = torch.zeros((basis.shape[1], Y.shape[1]), device=device, dtype=torch.float64, requires_grad=True)
    intercept = average.clamp_min(1e-5).log().detach().requires_grad_()
    parameters = [weights, baseline_weights, intercept]
    optimizer = torch.optim.LBFGS(parameters, lr=1., max_iter=cfg.max_iterations,
        tolerance_grad=cfg.gradient_tolerance, tolerance_change=1e-9,
        history_size=25, line_search_fn='strong_wolfe')
    calls = 0

    def objective():
        eta = X @ weights + intercept
        eta = eta + (B[:, None] * (temporal @ baseline_weights)[None]).reshape(Y.shape)
        # A finite extension only protects rejected line-search proposals; verify the
        # final solution lies in the exact exponential portion of the objective.
        mu = torch.exp(eta.clamp(max=20))
        mu = mu * (1 + torch.relu(eta - 20))
        loss = (((mu - Y * eta) * M).sum(0, dtype=torch.float64) / exposure / normalization).sum()
        loss = loss + .5 * ridge * (weights.square().sum() + baseline_weights.square().sum())
        return loss, eta

    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad()
        loss, _ = objective()
        loss.backward()
        return loss

    optimizer.step(closure)
    closure()
    if polish:
        # Shared L-BFGS curvature can converge slowly for heterogeneous neurons.
        # Independently polish each convex GLM before drawing final comparisons.
        initial = np.vstack([weights.detach().cpu().numpy(), baseline_weights.detach().cpu().numpy(),
                             intercept.detach().cpu().numpy()[None]])
        temporal_rows = np.tile(basis, (len(baseline), 1)).astype(float)
        base_rows = np.repeat(base, 35, axis=0)
        denominator = (exposure * normalization).cpu().numpy()

        def polish_neuron(n):
            valid = mask[:, n]
            z = np.column_stack([x[valid], temporal_rows[valid] * base_rows[valid, n, None],
                                 np.ones(valid.sum())]).astype(float)
            observed = y[valid, n].astype(float)

            def evaluate(beta):
                eta = z @ beta
                clipped = np.exp(np.minimum(eta, 20))
                mu = clipped * (1 + np.maximum(eta - 20, 0))
                value = np.sum(mu - observed * eta) / denominator[n] + .5 * ridge * np.sum(beta[:-1] ** 2)
                gradient = z.T @ ((clipped - observed) / denominator[n])
                gradient[:-1] += ridge * beta[:-1]
                return value, gradient

            result = minimize(evaluate, initial[:, n], jac=True, method='L-BFGS-B',
                              options=dict(maxiter=1500, ftol=1e-15, gtol=cfg.gradient_tolerance / 5, maxls=40))
            if not np.isfinite(result.x).all():
                raise ValueError(f'Nonfinite independent GLM fit for neuron {n}')
            return result.x

        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=cfg.cpu_threads) as pool:
            solution = np.stack(list(pool.map(polish_neuron, range(y.shape[1]))), axis=1)
        with torch.no_grad():
            weights.copy_(torch.as_tensor(solution[:X.shape[1]], device=device))
            baseline_weights.copy_(torch.as_tensor(solution[X.shape[1]:-1], device=device))
            intercept.copy_(torch.as_tensor(solution[-1], device=device))
        closure()
    gradient = max(float(p.grad.abs().max()) for p in parameters)
    with torch.no_grad():
        _, training_eta = objective()
        if training_eta[M.bool()].max() >= 20 or not torch.isfinite(training_eta).all():
            raise ValueError(f'Poisson fit left the exact finite exponential range: '
                             f'min={training_eta.min().item()}, max={training_eta.max().item()}, gradient={gradient}')
        ex = torch.as_tensor(evaluation, dtype=torch.float64, device=device)
        eb = torch.as_tensor(eval_base, dtype=torch.float64, device=device)
        eta = ex @ weights + intercept + (eb[:, None] * (temporal @ baseline_weights)[None]).reshape(len(ex), -1)
        if not torch.isfinite(eta).all() or eta.max() > 300:
            raise ValueError('Nonfinite or explosively large validation predictions')
        rate = (eta.exp() / .1).reshape(len(eval_baseline), 35, -1).permute(0, 2, 1).cpu().numpy()
        fitted = dict(weights=weights.detach().cpu().numpy(), baseline_weights=baseline_weights.detach().cpu().numpy(),
                      intercept=intercept.detach().cpu().numpy(), design_mean=mean, design_std=std,
                      keep=keep, baseline_mean=base_mean, baseline_std=base_std)
    info = dict(gradient=gradient, iterations=int(optimizer.state[weights].get('n_iter', 0)),
                calls=calls, features=int(keep.sum()), converged=gradient < cfg.gradient_tolerance * 5,
                independently_polished=polish)
    return rate, fitted, info
