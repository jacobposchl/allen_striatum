"""Exact balanced transport between equal-weight trial clouds."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def ground_cost(x, y, metric):
    if metric == 'euclidean':
        return torch.cdist(x, y).square()
    # Inputs have already been normalized separately at each trial.
    return (1 - x @ y.transpose(-1, -2)).clamp_min(0)


@torch.inference_mode()
def condition_distances(clouds, metric, cfg):
    """Return centroid and exact OT matrices in squared-distance cost units."""
    x = torch.as_tensor(clouds, dtype=torch.float64, device=cfg.device)
    if metric == 'cosine':
        norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        if bool((norms <= 1e-12).any()):
            raise ValueError('Cosine distance is undefined for a zero trial vector.')
        x = x / norms
    means = x.mean(1)
    # Same ambient geometry as OT: cosine point cost is half squared Euclidean
    # on unit vectors. Do not renormalize the resulting cloud centroids.
    centroid = torch.cdist(means, means).square() * (.5 if metric == 'cosine' else 1)
    n = len(x)
    pairs = np.array(np.triu_indices(n)).T
    result = np.zeros((n, n))
    for start in range(0, len(pairs), int(cfg.transport.batch_size)):
        selected = pairs[start:start + int(cfg.transport.batch_size)]
        costs = ground_cost(x[selected[:, 0]], x[selected[:, 1]], metric)
        # Equal counts and uniform mass imply an exact assignment solution.
        # This is distribution matching, not matching trials by their index.
        values = np.array([matrix[linear_sum_assignment(matrix)].mean()
                           for matrix in costs.cpu().numpy()])
        result[selected[:, 0], selected[:, 1]] = values
        result[selected[:, 1], selected[:, 0]] = values
    centroid = centroid.cpu().numpy()
    np.testing.assert_allclose(result.diagonal(), 0, atol=1e-9)
    np.fill_diagonal(result, 0)
    np.fill_diagonal(centroid, 0)
    if (result - centroid).min() < -1e-8:
        raise ValueError('Transport cost cannot be below the squared centroid distance.')
    np.testing.assert_allclose(result, result.T, atol=1e-10)
    return centroid, result
