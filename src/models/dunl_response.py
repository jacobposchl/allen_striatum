"""Masked Poisson inference around the published, tied-weight DUNL dictionary.

Reference model is pinned in configuration. Adaptations are missing-bin likelihood,
unobserved edge padding, bounded log intensity, and rate-adaptive inference steps.
"""
import hashlib
import importlib.util
import math

import torch
from torch.nn import functional as F


def load_reference(path, expected_sha256):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('DUNL reference source does not match the pinned version')
    spec = importlib.util.spec_from_file_location('dunl_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DUNL1D


def make_model(reference, kernels, length, sparsity, cfg, device):
    params = dict(unrolling_num=int(cfg.unrolling_steps), kernel_num=kernels,
        kernel_length=length, unrolling_mode='fista', code_sparse_regularization=float(sparsity),
        code_sparse_regularization_decay=1., code_nonneg=True,
        unrolling_alpha=float(cfg.inference_step), model_distribution='poisson')
    # Smooth initial kernels; the complete kernel samples remain trainable.
    h = torch.randn(kernels, 1, length)
    t = torch.arange(-6, 7, dtype=h.dtype)
    smoother = torch.exp(-.5*(t/2)**2)
    h = F.conv1d(h, (smoother/smoother.sum())[None, None], padding=6)
    h = F.normalize(h, dim=-1)
    return reference(params, H=h).to(device)


def masked_encode(model, counts, observed, baseline, pad=True, adaptive_step=True):
    """FISTA encoder using reference decoder and proximal operator; no hidden counts."""
    length = model.kernel_length
    padding = length-1 if pad else 0
    if baseline.shape[-1] > 1 and padding:
        baseline = F.pad(baseline, (padding, padding), mode='replicate')
    y = F.pad(torch.where(observed.bool(), counts, 0.), (padding, padding))
    mask = F.pad(observed.expand_as(counts), (padding, padding))
    code = y.new_zeros((len(y), model.kernel_num, y.shape[-1]-length+1))
    extrapolated = code
    momentum = 1.
    maximum_step = model.unrolling_alpha
    if adaptive_step:
        maximum_step = maximum_step/(model.kernel_num*(1+baseline.exp().mean(dim=-1, keepdim=True)))
        # Young's convolution inequality bounds the dictionary operator norm.
        # Scaling by current intensity prevents the Poisson Hessian from exploding.
        norm_bound = model.H.detach().abs().sum(dim=-1).square().sum().clamp_min(1.)
    for _ in range(model.unrolling_num):
        log_rate = model.decode(extrapolated, baseline).clamp(-12., 5.)
        step = maximum_step
        if adaptive_step:
            intensity = (log_rate.detach().exp()*mask).amax(dim=-1, keepdim=True).clamp_min(1e-4)
            step = torch.minimum(maximum_step, .8/(norm_bound*intensity))
        residual = (y-log_rate.exp())*mask
        update = extrapolated+step*F.conv1d(residual, model.H)
        # Same nonnegative soft-threshold operator as reference, with row-wise step.
        next_code = F.relu(update-step*model.code_sparse_regularization)
        next_momentum = (1+math.sqrt(1+4*momentum**2))/2
        extrapolated = next_code+(momentum-1)/next_momentum*(next_code-code)
        code, momentum = next_code, next_momentum
    log_rate = model.decode(code, baseline).clamp(-12., 5.)
    if padding:
        log_rate = log_rate[..., padding:-padding]
    return log_rate, code


def predict(model, counts, observed, background=None, background_only=False):
    visible = torch.where(observed.bool(), counts, 0.)
    if background is None:
        mean = visible.sum(dim=-1, keepdim=True)/observed.sum(dim=-1, keepdim=True)
        baseline = mean.clamp_min(1e-4).log()
    else:
        background = background.clamp_min(1e-5)
        ratio = visible.sum(dim=-1, keepdim=True)/(background*observed).sum(dim=-1, keepdim=True)
        baseline = (background*ratio.clamp_min(1e-4)).clamp_min(1e-5).log()
    if background_only:
        return baseline.expand_as(counts), None
    return masked_encode(model, counts, observed, baseline)
