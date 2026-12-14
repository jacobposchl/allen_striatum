"""Masked normalized-response substitution geometry for neuron and trial codes."""
import torch
from torch.nn import functional as F

from src.training.population_geometry import swap_ranking_loss


def substitution_repulsion_loss(codes, harm, margin, min_harm):
    """Separate harmful swaps on the unit sphere; stop pushing beyond the margin."""
    if not 0 < margin <= 2 or min_harm < 0:
        raise ValueError('Repulsion requires 0 < margin <= 2 and min_harm >= 0')
    codes = F.normalize(codes.float(), dim=-1)
    distances = torch.cdist(codes, codes, compute_mode='donot_use_mm_for_euclid_dist')
    pairs = torch.triu(harm.detach() > min_harm, diagonal=1)
    count = pairs.sum()
    penalties = (margin - distances).clamp_min(0).square()
    loss = penalties.masked_fill(~pairs, 0).sum() / count.clamp_min(1)
    return loss, dict(geometry_repulsion_loss=loss.detach().item(),
                      geometry_repulsion_pairs=count.item(),
                      geometry_repulsion_active_pairs=(pairs & (distances < margin)).sum().item())


def reconstruction_geometry_loss(codes, harm, cfg):
    loss, stats = swap_ranking_loss(codes.float(), harm, cfg.margin, cfg.min_harm_gap)
    repulsion = cfg.get('repulsion')
    if repulsion is not None:
        if repulsion.weight < 0:
            raise ValueError('Repulsion weight must be nonnegative')
        extra, extra_stats = substitution_repulsion_loss(codes, harm, repulsion.margin, repulsion.min_harm)
        stats.update(extra_stats)
        stats['geometry_ranking_loss'] = loss.detach().item()
        loss = loss + repulsion.weight * extra
        stats['geometry_loss'] = loss.detach().item()
    return loss, stats


def masked_error(prediction, target, hidden, weights=None):
    per_unit = ((prediction.float() - target) ** 2 * hidden).sum(-1) / hidden.sum(-1).clamp_min(1)
    per_trial = per_unit.mean(-1)
    return per_trial.mean() if weights is None else (per_trial * weights).sum() / weights.sum()


@torch.no_grad()
def substitution_harm(model, identities, states, targets, hidden, unit_indices, weights):
    batch = len(states)
    trial_scores = states.new_empty(batch, batch, dtype=torch.float32)
    for donor in range(batch):
        prediction = model.predict(identities, states[donor:donor + 1]).expand(batch, -1, -1)
        error = ((prediction.float() - targets) ** 2 * hidden).sum(-1) / hidden.sum(-1).clamp_min(1)
        trial_scores[:, donor] = error.mean(-1)
    trial_harm = trial_scores - trial_scores.diagonal()[:, None]
    trial_harm = (trial_harm + trial_harm.T) / 2

    selected = identities[unit_indices]
    target, mask = targets[:, unit_indices], hidden[:, unit_indices]
    neuron_scores = states.new_empty(len(selected), len(selected), dtype=torch.float32)
    for donor in range(len(selected)):
        prediction = model.predict(selected[donor:donor + 1], states)
        error = ((prediction.float() - target) ** 2 * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        neuron_scores[:, donor] = (error * weights[:, None]).sum(0) / weights.sum()
    neuron_harm = neuron_scores - neuron_scores.diagonal()[:, None]
    return trial_harm.detach(), ((neuron_harm + neuron_harm.T) / 2).detach()


def geometry_losses(model, identities, states, targets, hidden, indices, weights, cfg):
    trial_harm, neuron_harm = substitution_harm(model, identities, states, targets, hidden, indices, weights)
    trial_loss, trial_stats = reconstruction_geometry_loss(states, trial_harm, cfg)
    neuron_loss, neuron_stats = reconstruction_geometry_loss(identities[indices], neuron_harm, cfg)
    return trial_loss, neuron_loss, trial_stats, neuron_stats, trial_harm, neuron_harm
