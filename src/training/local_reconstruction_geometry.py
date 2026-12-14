"""Detached population and within-neuron state substitution costs."""
import math

import torch


@torch.no_grad()
def population_swap_harm(model, identities, states, features, targets, chunk_size=4):
    """Query local activity stays fixed; donor population state also reconditions its local code."""
    batch, neurons = targets.shape[:2]
    scores = states.new_empty(batch, batch)
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        identity = identities[start:stop, None].expand(-1, batch, -1, -1)
        donor = states[None, :, None].expand(stop - start, -1, neurons, -1)
        local_features = features[start:stop, None].expand(-1, batch, -1, -1)
        local = model.condition_local(local_features, identity, donor)
        rate = model.decode(identity, donor, local)
        scores[start:stop] = (rate - targets[start:stop, None] * rate.log()).mean((-1, -2))
    increase = scores - scores.diagonal()[:, None]
    return (increase + increase.T) / 2


@torch.no_grad()
def local_swap_harm(model, identities, states, local_codes, targets, chunk_size=4):
    """Homogeneous session batch: swap only the same neuron's local code across trials."""
    batch, neurons = targets.shape[:2]
    scores = states.new_empty(neurons, batch, batch)
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        identity = identities[start:stop, None].expand(-1, batch, -1, -1)
        context = states[start:stop, None, None].expand(-1, batch, neurons, -1)
        donor = local_codes[None].expand(stop - start, -1, -1, -1)
        rate = model.decode(identity, context, donor)
        score = (rate - targets[start:stop, None] * rate.log()).mean(-1)
        scores[:, start:stop] = score.permute(2, 0, 1)
    increase = scores - scores.diagonal(dim1=-2, dim2=-1)[..., None]
    return (increase + increase.transpose(-1, -2)) / 2


def local_ranking_loss(local_codes, harm, margin=.1, min_harm_gap=.001):
    codes = local_codes.transpose(0, 1)
    distances = torch.cdist(codes, codes, compute_mode='donot_use_mm_for_euclid_dist') / math.sqrt(codes.shape[-1])
    batch = codes.shape[1]
    candidates = ~torch.eye(batch, dtype=torch.bool, device=codes.device)
    ordered = harm.detach()[:, :, None, :] - harm.detach()[:, :, :, None] > min_harm_gap
    ordered &= candidates[None, :, :, None] & candidates[None, :, None, :]
    difference = distances[:, :, :, None] - distances[:, :, None, :]
    per_unit_count = ordered.sum((1, 2, 3))
    per_unit_loss = (margin + difference).clamp_min(0).masked_fill(~ordered, 0).sum((1, 2, 3)) / per_unit_count.clamp_min(1)
    # Equal neuron weighting prevents units with more eligible comparisons dominating.
    eligible = per_unit_count > 0
    loss = per_unit_loss.sum() / eligible.sum().clamp_min(1)
    credit = (difference < 0).to(codes.dtype) + .5 * (difference == 0)
    count = per_unit_count.sum()
    accuracy = credit.masked_fill(~ordered, 0).sum() / count.clamp_min(1)
    return loss, dict(geometry_triplets=count.item(), geometry_ranking_accuracy=accuracy.item(),
                      geometry_units=eligible.sum().item())


@torch.no_grad()
def static_code_swap_harm(model, identities, codes, states, targets, chunk_size=4):
    """Same-session trials: keep neuron identity/code fixed and substitute population state."""
    batch, neurons = targets.shape[:2]
    scores = states.new_empty(neurons, batch, batch)
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        identity = identities[start:stop, None].expand(-1, batch, -1, -1)
        fixed_codes = codes[start:stop, None].expand(-1, batch, -1, -1)
        donor = states[None, :, None].expand(stop - start, -1, neurons, -1)
        rate = model.decode(identity, fixed_codes, donor)
        score = (rate - targets[start:stop, None] * rate.log()).mean(-1)
        scores[:, start:stop] = score.permute(2, 0, 1)
    increase = scores - scores.diagonal(dim1=-2, dim2=-1)[..., None]
    neuron_harm = (increase + increase.transpose(-1, -2)) / 2
    return neuron_harm.mean(0), neuron_harm
