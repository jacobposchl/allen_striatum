"""Weighted Lloyd k-means with k-means++ initialization on a torch device."""
import torch


@torch.inference_mode()
def fit_kmeans(values, k, seed, n_init=10, max_iter=150, tolerance=1e-4, weights=None):
    if values.ndim != 2 or not 1 < k <= len(values) or not torch.isfinite(values).all():
        raise ValueError('Expected finite points and a valid cluster count.')
    weights = torch.ones(len(values), device=values.device) if weights is None else weights
    if (weights < 0).any() or (weights > 0).sum() < k:
        raise ValueError('Insufficient positive-weight points.')
    squared = values.square().sum(1)
    weighted_values = values * weights[:, None]
    total = weights.sum()
    mean = weighted_values.sum(0) / total
    variance = ((squared * weights).sum() / total - mean.square().sum()) / values.shape[1]
    threshold = float(variance.clamp_min(0) * tolerance)
    generator = torch.Generator(device=values.device).manual_seed(seed)
    best = None
    for initialization in range(n_init):
        first = torch.multinomial(weights, 1, generator=generator).item()
        centers = [values[first]]
        nearest = (values - centers[0]).square().sum(1)
        for _ in range(1, k):
            probabilities = nearest * weights
            if probabilities.sum() <= 0:
                raise ValueError('Fewer distinct points than requested clusters.')
            next_index = torch.multinomial(probabilities, 1, generator=generator).item()
            centers.append(values[next_index])
            nearest = torch.minimum(nearest, (values - centers[-1]).square().sum(1))
        centers = torch.stack(centers)
        converged = False
        for iteration in range(max_iter):
            distances = (squared[:, None] + centers.square().sum(1)[None] - 2 * values @ centers.T).clamp_min_(0)
            minima, labels = distances.min(1)
            masses = torch.zeros(k, device=values.device).index_add_(0, labels, weights)
            sums = torch.zeros_like(centers).index_add_(0, labels, weighted_values)
            new_centers = sums / masses.clamp_min(1e-20)[:, None]
            empty = torch.nonzero(masses == 0).flatten()
            if len(empty):
                replacements = torch.topk(minima * weights, len(empty)).indices
                new_centers[empty] = values[replacements]
            shift = (centers - new_centers).square().sum()
            centers = new_centers
            if shift <= threshold:
                converged = True
                break
        distances = (squared[:, None] + centers.square().sum(1)[None] - 2 * values @ centers.T).clamp_min_(0)
        minima, labels = distances.min(1)
        inertia = float((minima * weights).sum())
        if best is None or inertia < best['inertia']:
            best = dict(centers=centers.clone(), labels=labels.clone(), inertia=inertia,
                        iterations=iteration + 1, converged=converged)
    return best
