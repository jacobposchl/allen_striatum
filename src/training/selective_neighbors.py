"""Evidence-gated neighbor sharing and bounded reconstruction focus."""
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def rate_matched_candidates(query, pool, query_rates, rates, sessions, anchor_session,
                            nearest, max_rate_ratio):
    similarities = F.normalize(query.float(), dim=-1) @ F.normalize(pool.float(), dim=-1).T
    sessions = np.asarray(sessions)
    ratio = torch.as_tensor(np.abs(np.log(np.maximum(query_rates[:, None], 1e-6) /
                                           np.maximum(rates[None], 1e-6))), device=query.device)
    allowed = (ratio <= np.log(max_rate_ratio)) & torch.as_tensor(
        sessions != anchor_session, device=query.device)[None]
    similarities.masked_fill_(~allowed, -torch.inf)
    selected, valid = [], []
    for _ in range(nearest):
        score, index = similarities.max(1)
        selected.append(index); valid.append(torch.isfinite(score))
        chosen_sessions = sessions[index.cpu().numpy()]
        similarities.masked_fill_(torch.as_tensor(sessions[None] == chosen_sessions[:, None],
                                                 device=query.device), -torch.inf)
    return torch.stack(selected, 1).cpu().numpy(), torch.stack(valid, 1)


def prediction_errors(model, codes, states, targets, hidden):
    """Per-trial masked errors for anchor × candidate codes, at fixed trial states."""
    prediction = model.decode(codes[None].expand(len(states), -1, -1, -1),
        states.detach()[:, None, None].expand(-1, codes.shape[0], codes.shape[1], -1)).float()
    return ((prediction-targets[:, :, None]).square()*hidden[:, :, None]).sum(-1) / \
        hidden.sum(-1)[:, :, None].clamp_min(1)


@torch.no_grad()
def evidence_gates(own, donor, zero, valid, options):
    """Require both disjoint calibration halves to agree; these are heuristic SE gates."""
    if len(own) < 8 or len(own) % 2:
        raise ValueError('Calibration requires two equal sets of at least four trials')
    distinct, share = valid.clone(), valid.clone()
    for indices in torch.arange(len(own), device=own.device).chunk(2):
        gap = donor[indices] - own[indices, :, None]
        mean = gap.mean(0)
        uncertainty = options.standard_errors*gap.std(0, unbiased=True)/len(indices)**.5
        improvement = zero[indices]-own[indices]
        useful = improvement.mean(0) > options.standard_errors*improvement.std(0, unbiased=True)/len(indices)**.5
        distinct &= (mean-uncertainty > options.equivalence_margin) & useful[:, None]
        share &= (mean.abs()+uncertainty < options.equivalence_margin) & useful[:, None]
    if (distinct & share).any():
        raise RuntimeError("A neighbor cannot be both distinct and interchangeable")
    # No inverse-rate weighting: the reliable evidence, not rarity alone, earns focus.
    strength = ((donor-own[:, :, None]).mean(0)/options.equivalence_margin).clamp(0, 1)
    focus = (strength*distinct).amax(1).clamp(max=options.max_extra_weight)
    return focus, share, distinct


def selective_loss(own_errors, donor_errors, weights, focus, share):
    own = (own_errors*weights[:, None]).sum(0)/weights.sum()
    donor = (donor_errors*weights[:, None, None]).sum(0)/weights.sum()
    focus_loss = (own*focus.detach()).mean()
    # Average over all candidates, so a single accepted pair cannot get an enormous weight.
    share_loss = (donor*share.detach()).mean()
    return focus_loss, share_loss
