"""Frozen-feature ridge readouts with nested selection and training-only transforms."""
import numpy as np
import torch
from scipy.spatial.distance import cdist


def folds(size, count, seed):
    order = np.random.default_rng(seed).permutation(size)
    return [(np.setdiff1d(np.arange(size), test), np.sort(test))
            for test in np.array_split(order, count)]


def transform_features(features, train, test, whiten, whitening_rtol=1e-5):
    """Fit scaling or PCA whitening exclusively to the readout fitting rows."""
    x = np.asarray(features[train], dtype=float)
    v = np.asarray(features[test], dtype=float)
    mean = x.mean(0)
    x, v = x - mean, v - mean
    scale = np.maximum(x.std(0), 1e-8)
    x, v = x / scale, v / scale
    if whiten:
        if x.ndim != 2:
            raise ValueError('Whitening is for shared population features')
        _, singular, axes = np.linalg.svd(x, full_matrices=False)
        # Stored latents are float32. Do not amplify the LayerNorm null direction.
        keep = singular > max(singular.max() * whitening_rtol, 1e-10)
        if not keep.any():
            return np.zeros((len(train), 1)), np.zeros((len(test), 1))
        mapping = axes[keep].T / (singular[keep] / np.sqrt(len(train)))
        return x @ mapping, v @ mapping
    return x, v


class ReadoutOperator:
    """A grid of linear smoothers, reusable for true and shuffled response targets."""
    def __init__(self, features, train, test, kind, whiten, alphas, lengths, device, whitening_rtol=1e-5):
        self.train, self.test, self.kind = train, test, kind
        x, v = transform_features(features, train, test, whiten, whitening_rtol)
        self.device = device
        if kind == 'linear':
            # The first dimension indexes neurons, or broadcasts for shared features.
            if x.ndim == 2:
                x, v = x[None], v[None]
            else:
                x, v = x.transpose(1, 0, 2), v.transpose(1, 0, 2)
            x, v = x / np.sqrt(x.shape[-1]), v / np.sqrt(x.shape[-1])
            covariance = x.transpose(0, 2, 1) @ x
            values, vectors = np.linalg.eigh(covariance)
            precision = np.stack([(vectors / (np.maximum(values, 0) + len(train) * alpha)[:, None])
                                  @ vectors.transpose(0, 2, 1) for alpha in alphas])
            self.x = torch.as_tensor(x, dtype=torch.float32, device=device)
            self.v = torch.as_tensor(v, dtype=torch.float32, device=device)
            self.precision = torch.as_tensor(precision, dtype=torch.float32, device=device)
            self.parameters = [(float(alpha), np.nan) for alpha in alphas]
        elif kind == 'rbf':
            if x.ndim != 2:
                raise ValueError('RBF readouts use shared features')
            distance = cdist(x, x, 'sqeuclidean')
            cross = cdist(v, x, 'sqeuclidean')
            positive = distance[np.triu_indices(len(x), 1)]
            scale = np.median(positive[positive > 1e-12]) if np.any(positive > 1e-12) else 1.
            matrices, self.parameters = [], []
            for length in lengths:
                kernel = np.exp(-distance / (2 * scale * length ** 2))
                other = np.exp(-cross / (2 * scale * length ** 2))
                mean = kernel.mean(0)
                kernel = kernel - mean[None] - mean[:, None] + mean.mean()
                other = other - mean[None] - other.mean(1, keepdims=True) + mean.mean()
                values, vectors = np.linalg.eigh(kernel)
                projected = other @ vectors
                for alpha in alphas:
                    matrices.append((projected / (np.maximum(values, 0) + len(train) * alpha)) @ vectors.T)
                    self.parameters.append((float(alpha), float(length)))
            self.matrices = torch.as_tensor(np.stack(matrices), dtype=torch.float32, device=device)
        else:
            raise ValueError(f'Unknown readout: {kind}')

    def predict(self, targets):
        y = targets[self.train]
        mean = y.mean(0, keepdim=True)
        centered = y - mean
        if self.kind == 'linear':
            rhs = self.x.transpose(-2, -1) @ centered.permute(1, 0, 2)
            coefficients = self.precision @ rhs[None]
            result = (self.v[None] @ coefficients).permute(0, 2, 1, 3)
        else:
            result = (self.matrices @ centered.flatten(1)).reshape(
                len(self.parameters), len(self.test), y.shape[1], y.shape[2])
        return result + mean[None]


def group_errors(predictions, targets, groups):
    return torch.stack([((predictions[..., start:stop] - targets[None, ..., start:stop]) ** 2).sum((1, 3))
                        for start, stop in groups], dim=-1)


def select_predictions(predictions, chosen, groups):
    output = torch.empty_like(predictions[0])
    for group, (start, stop) in enumerate(groups):
        for candidate in range(len(predictions)):
            units = chosen[:, group] == candidate
            output[:, units, start:stop] = predictions[candidate][:, units, start:stop]
    return output


class FrozenReadout:
    """Nested readout folds; the already-trained neural encoder is never refitted."""
    def __init__(self, features, kind, whiten, cfg, groups, outer=None):
        self.groups, self.device = groups, cfg.device
        self.outer = folds(len(features), cfg.outer_folds, cfg.seed) if outer is None else outer
        self.banks = []
        for fold, (train, test) in enumerate(self.outer):
            inner = []
            for fit, validation in folds(len(train), cfg.inner_folds, cfg.seed + 100 + fold):
                inner.append(ReadoutOperator(features, train[fit], train[validation], kind, whiten,
                                             cfg.alphas, cfg.rbf_lengths, cfg.device, cfg.whitening_rtol))
            outer_operator = ReadoutOperator(features, train, test, kind, whiten,
                                            cfg.alphas, cfg.rbf_lengths, cfg.device, cfg.whitening_rtol)
            self.banks.append((inner, outer_operator))
        all_rows = np.arange(len(features))
        self.full = ReadoutOperator(features, all_rows, all_rows, kind, whiten,
                                    cfg.alphas, cfg.rbf_lengths, cfg.device, cfg.whitening_rtol)

    @torch.inference_mode()
    def predict(self, targets, selection=None):
        y = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
        oof, baseline = torch.empty_like(y), torch.empty_like(y)
        full_errors, chosen_rows = None, []
        for fold, (inner, operator) in enumerate(self.banks):
            if selection is None:
                errors = sum(group_errors(item.predict(y), y[item.test], self.groups) for item in inner)
                chosen = errors.argmin(0)
            else:
                chosen = torch.as_tensor(selection['selected'][fold], device=self.device)
            predictions = operator.predict(y)
            oof[operator.test] = select_predictions(predictions, chosen, self.groups)
            baseline[operator.test] = y[operator.train].mean(0)
            test_errors = group_errors(predictions, y[operator.test], self.groups)
            full_errors = test_errors if full_errors is None else full_errors + test_errors
            chosen_rows.append(chosen.cpu().numpy())
        full_chosen = full_errors.argmin(0) if selection is None else torch.as_tensor(selection['full_selected'], device=self.device)
        fitted = select_predictions(self.full.predict(y), full_chosen, self.groups)
        return dict(oof=oof.cpu().numpy(), fitted=fitted.cpu().numpy(), baseline=baseline.cpu().numpy(),
                    selected=np.stack(chosen_rows), full_selected=full_chosen.cpu().numpy(),
                    parameters=self.full.parameters)


def score_predictions(targets, predictions, baseline, groups):
    """Per-unit R² relative to the appropriate fitted-trial mean response."""
    scores = []
    for start, stop in groups:
        y, p, b = targets[..., start:stop], predictions[..., start:stop], baseline[..., start:stop]
        denominator = ((y - b) ** 2).sum((0, 2))
        numerator = ((y - p) ** 2).sum((0, 2))
        scores.append(1 - np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 1e-10))
    return np.stack(scores, -1)
