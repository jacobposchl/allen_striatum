"""Global cross-session retrieval and differentiable donor reconstruction losses."""
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def cross_session_candidates(query, pool, pool_sessions, anchor_session, rng, nearest=2, random=1):
    """Nearest candidates from distinct other sessions, then random-session exploration."""
    sessions = np.asarray(pool_sessions)
    others = np.unique(sessions[sessions != anchor_session])
    if nearest < 1 or random < 0 or len(others) < nearest+random:
        raise ValueError('Insufficient distinct donor sessions or invalid neighbor counts')
    similarities = F.normalize(query.float(), dim=-1) @ F.normalize(pool.float(), dim=-1).T
    best_indices, best_scores, rows_by_session = [], [], []
    for session in others:
        rows = np.flatnonzero(sessions == session)
        rows_by_session.append(rows)
        indices = torch.as_tensor(rows, device=query.device)
        score, local = similarities[:, indices].max(1)
        best_indices.append(indices[local]); best_scores.append(score)
    best_indices = torch.stack(best_indices, 1)
    selected_sessions = torch.stack(best_scores, 1).topk(nearest, dim=1).indices
    result = best_indices.gather(1, selected_sessions).cpu().numpy()
    if random:
        extra = np.empty((len(query), random), dtype=np.int64)
        for i, chosen in enumerate(selected_sessions.cpu().numpy()):
            available = np.setdiff1d(np.arange(len(others)), chosen)
            for j, session_idx in enumerate(rng.choice(available, random, replace=False)):
                extra[i, j] = rng.choice(rows_by_session[session_idx])
        result = np.column_stack((result, extra))
    if (sessions[result] == anchor_session).any():
        raise RuntimeError('A donor came from the anchor session')
    return result


def soft_donor_loss(errors, temperature):
    """Good substitutes get more weight; errors retain their direct reconstruction graph."""
    if temperature <= 0 or errors.ndim != 2:
        raise ValueError('Expected anchor × donor errors and a positive temperature')
    weights = torch.softmax(-errors.detach().float()/temperature, dim=-1)
    return (weights*errors).sum(-1).mean(), weights


def neuron_donor_loss(model, donor_codes, anchor_states, targets, hidden, trial_weights, temperature):
    """Donor neuron codes [A,K,D] reconstruct A recipients at fixed anchor trial states."""
    batch, anchors, bins = targets.shape
    candidates = donor_codes.shape[1]
    prediction = model.decode(
        donor_codes[None].expand(batch, -1, -1, -1),
        anchor_states.detach()[:, None, None].expand(-1, anchors, candidates, -1)).float()
    error = ((prediction-targets[:, :, None]).square()*hidden[:, :, None]).sum(-1)
    error = error/hidden.sum(-1)[:, :, None].clamp_min(1)
    errors = (error*trial_weights[:, None, None]).sum(0)/trial_weights.sum()
    return soft_donor_loss(errors, temperature)


def trial_donor_loss(model, anchor_codes, donor_states, targets, hidden, temperature):
    """Donor trial codes [A,K,D] reconstruct A trials with fixed recipient neurons."""
    anchors, candidates, _ = donor_states.shape
    neurons = len(anchor_codes)
    prediction = model.decode(
        anchor_codes.detach()[None, None].expand(anchors, candidates, -1, -1),
        donor_states[:, :, None].expand(-1, -1, neurons, -1)).float()
    error = ((prediction-targets[:, None]).square()*hidden[:, None]).sum(-1)
    errors = (error/hidden.sum(-1)[:, None].clamp_min(1)).mean(-1)
    return soft_donor_loss(errors, temperature)
