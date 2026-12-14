"""Shared event design and independent, regularized Poisson models for each neuron."""
import numpy as np
import torch


EARLY_MODELS = {'Baseline': ['Context'], 'Cue': ['Context', 'Cue'],
                'Response': ['Context', 'Response'], 'Both': ['Context', 'Cue', 'Response']}
FULL_MODELS = {'Baseline': ['Context'], 'Full': ['Context', 'Cue', 'Response', 'Licking', 'Outcome'],
               'No licking': ['Context', 'Cue', 'Response', 'Outcome'],
               'No outcome': ['Context', 'Cue', 'Response', 'Licking']}


def raised_cosines(lags, centers):
    """Smooth interpolation between neighboring centers, zero outside their support."""
    centers = np.asarray(centers, float)
    lags = np.asarray(lags, float)
    result = np.zeros((*lags.shape, len(centers)), np.float32)
    index = np.searchsorted(centers, lags, side='right')-1
    for k in range(len(centers)-1):
        selected = (index == k) & (lags <= centers[-1])
        phase = (lags-centers[k])/(centers[k+1]-centers[k])
        weight = .5*(1+np.cos(np.pi*np.clip(phase, 0, 1)))
        result[..., k] += np.where(selected, weight, 0)
        result[..., k+1] += np.where(selected, 1-weight, 0)
    result[..., -1] = np.where(lags == centers[-1], 1., result[..., -1])
    return result


def design(trials, lick_times, times, cfg, early=False):
    side = trials.animal_response.to_numpy(float)-.5
    reward = trials.condition.eq('Reward').to_numpy(float)-.5
    rt = (trials.choice_time-trials.goCue_start_time).to_numpy(float)
    chronological = trials.goCue_start_time.to_numpy(float)
    chronological = 2*(chronological-chronological.min())/max(np.ptp(chronological), 1)-1
    probability = trials.chosen_reward_probability.to_numpy(float)
    context = np.column_stack([chronological, chronological**2, chronological**3,
                                side, probability, np.log(np.maximum(rt, .001))])
    context = np.broadcast_to(context[:, None], (len(trials), len(times), context.shape[1]))
    centers = np.asarray(cfg.event_centers_s)
    if early:
        centers = centers[centers <= 1.5]
    cue = np.broadcast_to(raised_cosines(times, centers), (len(trials), len(times), len(centers)))
    response = raised_cosines(times[None]-rt[:, None], centers)
    # The same choice-specific flexibility is supplied to both alignment models.
    pieces = {'Context': context, 'Cue': np.concatenate([cue, cue*side[:, None, None]], axis=-1),
              'Response': np.concatenate([response, response*side[:, None, None]], axis=-1)}
    if not early:
        licking = []
        for trial_licks in lick_times:
            by_side = []
            for events in trial_licks:
                value = raised_cosines(times[:, None]-events[None], cfg.lick_centers_s).sum(axis=1)
                by_side.append(value)
            licking.append(np.concatenate(by_side, axis=-1))
        pieces['Licking'] = np.stack(licking)
        outcome_lag = (trials.outcome_time-trials.goCue_start_time).to_numpy(float)
        outcome = raised_cosines(times[None]-outcome_lag[:, None], cfg.outcome_centers_s)
        pieces['Outcome'] = np.concatenate([outcome*reward[:, None, None],
            outcome*(reward*side)[:, None, None]], axis=-1)
    return pieces


def fit_poisson(x, y, alphas, cfg, device='cuda'):
    """Fit separable neuron likelihoods in batches; alphas can differ by neuron."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    active = scale > 1e-7
    scale = np.maximum(scale, .05)
    z = np.column_stack([np.ones(len(x)), (x[:, active]-mean[active])/scale[active]])
    xt = torch.as_tensor(z, dtype=torch.float32, device=device)
    fitted, diagnostics = [], []
    for first in range(0, y.shape[1], cfg.unit_batch_size):
        last = min(first+cfg.unit_batch_size, y.shape[1])
        yt = torch.as_tensor(y[:, first:last], dtype=torch.float32, device=device)
        activity = yt.mean(dim=0).clamp_min(1e-4)
        alpha = torch.as_tensor(np.asarray(alphas)[first:last], dtype=torch.float32, device=device)
        beta = torch.zeros((z.shape[1], last-first), dtype=torch.float32, device=device, requires_grad=True)
        with torch.no_grad():
            beta[0] = activity.log()
        optimizer = torch.optim.LBFGS([beta], max_iter=cfg.optimizer_iterations,
            tolerance_grad=1e-9, tolerance_change=1e-10, history_size=20, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad()
            eta = xt@beta
            loss = ((eta.exp()-yt*eta).mean(dim=0)/activity + .5*alpha*(beta[1:]**2).sum(dim=0)).sum()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite event-model Poisson loss')
            loss.backward()
            return loss

        for attempt in range(cfg.optimizer_rounds):
            if attempt == 1:
                # Summed float32 likelihoods can stop resolving small improvements.
                # Refine unconverged fits in double precision without relaxing the check.
                xt, yt = xt.double(), yt.double()
                activity, alpha = activity.double(), alpha.double()
                beta = beta.detach().double().requires_grad_(True)
                optimizer = torch.optim.LBFGS([beta], max_iter=cfg.optimizer_iterations,
                    tolerance_grad=1e-9, tolerance_change=1e-12, history_size=20,
                    line_search_fn='strong_wolfe')
            optimizer.step(closure)
            with torch.no_grad():
                eta = xt@beta
                grad = xt.T@((eta.exp()-yt)/activity)/len(x)
                grad[1:] += alpha*beta[1:]
                largest = grad.abs().amax(dim=0)
            if largest.max().item() <= cfg.gradient_tolerance:
                break
        if largest.max().item() > cfg.gradient_tolerance:
            with torch.no_grad():
                beta = newton_refine(xt.double(), yt.double(), beta.detach().double(),
                    activity.double(), alpha.double(), cfg.gradient_tolerance)
                grad = xt.double().T@(((xt.double()@beta).exp()-yt.double())/activity.double())/len(x)
                grad[1:] += alpha.double()*beta[1:]
                largest = grad.abs().amax(dim=0)
            if largest.max().item() > cfg.gradient_tolerance:
                raise RuntimeError(f'Poisson fit did not converge: maximum scaled gradient {largest.max().item():.4g}')
        fitted.append(beta.detach().cpu().numpy())
        diagnostics.extend(largest.cpu().numpy().tolist())
        xt = xt.float()
    return dict(beta=np.concatenate(fitted, axis=1), mean=mean, scale=scale, active=active,
                gradient=np.asarray(diagnostics))


def newton_refine(x, y, beta, activity, alpha, tolerance):
    """Exact curvature refinement for difficult, correlated event predictors."""
    penalty = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    penalty[0, 0] = 0
    for _ in range(15):
        mu = (x@beta).exp()
        grad = x.T@((mu-y)/activity)/len(x)
        grad[1:] += alpha*beta[1:]
        unfinished = torch.where(grad.abs().amax(dim=0) > tolerance)[0]
        if not len(unfinished):
            break
        for indices in unfinished.split(8):
            weights = (mu[:, indices]/activity[indices]).T
            hessian = x.T[None]@(weights[:, :, None]*x[None])/len(x)
            hessian += alpha[indices, None, None]*penalty[None]
            step = torch.linalg.solve(hessian, grad[:, indices].T.unsqueeze(-1)).squeeze(-1).T
            old = beta[:, indices].clone()
            eta = x@old
            old_loss = ((eta.exp()-y[:, indices]*eta).mean(0)/activity[indices]
                        +.5*alpha[indices]*old[1:].square().sum(0))
            fraction = torch.ones(len(indices), device=x.device, dtype=x.dtype)
            for _ in range(30):
                candidate = old-step*fraction
                eta = x@candidate
                loss = ((eta.exp()-y[:, indices]*eta).mean(0)/activity[indices]
                        +.5*alpha[indices]*candidate[1:].square().sum(0))
                accepted = torch.isfinite(loss) & (loss <= old_loss+1e-12)
                if accepted.all():
                    break
                fraction[~accepted] *= .5
            if not accepted.all():
                raise RuntimeError('Newton refinement could not find a decreasing update')
            beta[:, indices] = candidate
    return beta


def predict(fit, x):
    z = np.column_stack([np.ones(len(x)), (x[:, fit['active']]-fit['mean'][fit['active']])/fit['scale'][fit['active']]])
    eta = z@fit['beta']
    if not np.isfinite(eta).all() or np.max(eta) > 40:
        raise ValueError('Nonfinite or exploding held-out event prediction')
    return np.exp(eta)


def log_likelihood(counts, prediction):
    return counts*np.log(np.maximum(prediction, 1e-12))-prediction


def fit_select_refit(pieces, counts, split, times, score_window, models, cfg):
    train, validation, test = [np.flatnonzero(split == name) for name in ['train', 'validation', 'test']]
    scored = (times >= score_window[0]) & (times < score_window[1])
    predictions, selections = {}, []
    for name, groups in models.items():
        x = np.concatenate([pieces[group] for group in groups], axis=-1)
        units = counts.shape[-1]
        y_train = counts[train].reshape(-1, units)
        chosen = np.zeros(units, int)
        best = np.full(units, -np.inf)
        for index, alpha in enumerate(cfg.ridge_alphas):
            fitted = fit_poisson(x[train].reshape(-1, x.shape[-1]), y_train,
                                np.full(units, alpha), cfg)
            predicted = predict(fitted, x[validation].reshape(-1, x.shape[-1])).reshape(len(validation), len(times), units)
            score = log_likelihood(counts[validation][:, scored], predicted[:, scored]).sum(axis=(0, 1))
            better = score > best
            chosen[better], best[better] = index, score[better]
        alphas = np.asarray(cfg.ridge_alphas)[chosen]
        combined = np.r_[train, validation]
        fitted = fit_poisson(x[combined].reshape(-1, x.shape[-1]), counts[combined].reshape(-1, units), alphas, cfg)
        predictions[name] = predict(fitted, x[test].reshape(-1, x.shape[-1])).reshape(len(test), len(times), units).astype(np.float32)
        for unit in range(units):
            selections.append(dict(local_unit=unit, model=name, alpha=float(alphas[unit]),
                                   gradient=float(fitted['gradient'][unit])))
        print(f'  {name}: fit and held-out prediction complete.', flush=True)
    return predictions, selections


def paired_statistics(gains, trial_rows, cfg, rng, two_sided=False):
    """Paired test-trial blocks; simultaneous neurons share signs and bootstrap draws."""
    blocks = trial_rows//cfg.statistic_block_trials
    unique = np.unique(blocks)
    summed = np.stack([gains[blocks == block].sum(axis=0) for block in unique])
    sizes = np.array([(blocks == block).sum() for block in unique])
    signs = rng.choice([-1., 1.], size=(cfg.signflip_repeats, len(unique)))
    null = signs@summed
    observed = summed.sum(axis=0)
    extreme = abs(null) >= abs(observed)[None] if two_sided else null >= observed[None]
    p = (1+extreme.sum(axis=0))/(cfg.signflip_repeats+1)
    draws = rng.integers(len(unique), size=(cfg.bootstrap_repeats, len(unique)))
    boot = summed[draws].sum(axis=1)/sizes[draws].sum(axis=1)[:, None]
    return p, np.quantile(boot, [.025, .975], axis=0), len(unique)
