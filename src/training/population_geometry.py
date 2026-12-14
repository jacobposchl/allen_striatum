"""Adapted from nuclr-neuron-matching: rank states by detached substitution harm."""
import math

import torch


@torch.no_grad()
def symmetric_swap_harm(decode, identities, states, targets, unit_mask, chunk_size=4):
    """Replace only population state; each query keeps its own neurons and targets."""
    batch, neurons, bins = targets.shape
    targets = targets.masked_fill(~unit_mask[..., None], 0)
    identities = identities.masked_fill(~unit_mask[..., None], 0)
    scores = states.new_empty(batch, batch)
    for start in range(0, batch, chunk_size):
        stop = min(start + chunk_size, batch)
        reference = identities[start:stop, None].expand(-1, batch, -1, -1)
        donor = states[None, :, None].expand(stop - start, -1, neurons, -1)
        rates = decode(reference, donor)
        nll = rates - targets[start:stop, None] * rates.log()
        nll = nll.masked_fill(~unit_mask[start:stop, None, :, None], 0)
        scores[start:stop] = nll.sum((-1, -2)) / (unit_mask[start:stop].sum(-1, keepdim=True) * bins)
    increase = scores - scores.diagonal()[:, None]
    return (increase + increase.T) / 2


def swap_ranking_loss(states, harm, margin=.1, min_harm_gap=.001):
    """Lower-harm donor states should be nearer; teacher scores receive no gradients."""
    distances = torch.cdist(states, states, compute_mode='donot_use_mm_for_euclid_dist') / math.sqrt(states.shape[-1])
    candidates = ~torch.eye(len(states), device=states.device, dtype=torch.bool)
    ordered = harm.detach()[:, None, :] - harm.detach()[:, :, None] > min_harm_gap
    ordered &= candidates[:, :, None] & candidates[:, None, :]
    difference = distances[:, :, None] - distances[:, None, :]
    triplets = ordered.sum()
    loss = (margin + difference).clamp_min(0).masked_fill(~ordered, 0).sum() / triplets.clamp_min(1)
    credit = (difference < 0).to(states.dtype) + .5 * (difference == 0)
    accuracy = credit.masked_fill(~ordered, 0).sum() / triplets.clamp_min(1)
    return loss, {'geometry_loss': loss.detach().item(), 'geometry_ranking_accuracy': accuracy.item(),
                  'geometry_triplets': triplets.item()}
