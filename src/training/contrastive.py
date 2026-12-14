"""Symmetric NuCLR/DCL loss with within-sample negatives and matched unit IDs."""
import torch


def _gather_rows(matrix, rows):
    return matrix.gather(1, rows.unsqueeze(-1).expand(*rows.shape, matrix.shape[-1]))


def rate_matched_denominator(logits, anchor_rates, candidate_rates, bandwidth, floor, min_hz):
    """Emphasize similar-rate negatives while preserving each anchor's total weight."""
    delta = (anchor_rates.detach().float().clamp_min(min_hz).log2()[..., None]
             - candidate_rates.detach().float().clamp_min(min_hz).log2()[:, None, :])
    weights = floor + (1-floor) * torch.exp(-.5 * (delta/bandwidth).square())
    valid = logits.isfinite()
    weights = weights.masked_fill(~valid, 0)
    count = valid.sum(-1, keepdim=True)
    weights = weights * count / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return logits + weights.clamp_min(1e-12).log()


def symmetric_nuclr_loss(
    first, second, anchor_rows_a, anchor_rows_b, anchor_mask,
    unit_mask_a, unit_mask_b, temperature=0.15, decoupled=True, full_denominator=True,
    anchor_weights=None, unit_rates_a=None, unit_rates_b=None,
    negative_rate_bandwidth=None, negative_rate_floor=.05, negative_rate_min_hz=.1,
):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    # Accumulate logits in float32 even under mixed precision.
    first, second = first.float(), second.float()
    similarity = torch.einsum("bnd,bmd->bnm", first, second) / temperature
    logits_a = _gather_rows(similarity, anchor_rows_a).masked_fill(~unit_mask_b[:, None], -torch.inf)
    logits_b = _gather_rows(similarity.transpose(1, 2), anchor_rows_b).masked_fill(~unit_mask_a[:, None], -torch.inf)
    positive_a = logits_a.gather(2, anchor_rows_b.unsqueeze(-1)).squeeze(-1)
    positive_b = logits_b.gather(2, anchor_rows_a.unsqueeze(-1)).squeeze(-1)
    denom_a, denom_b = logits_a, logits_b
    if decoupled:
        denom_a = denom_a.scatter(2, anchor_rows_b.unsqueeze(-1), -torch.inf)
        denom_b = denom_b.scatter(2, anchor_rows_a.unsqueeze(-1), -torch.inf)
    if full_denominator:
        same_a = _gather_rows(first @ first.transpose(1, 2) / temperature, anchor_rows_a)
        same_b = _gather_rows(second @ second.transpose(1, 2) / temperature, anchor_rows_b)
        same_a = same_a.masked_fill(~unit_mask_a[:, None], -torch.inf).scatter(2, anchor_rows_a.unsqueeze(-1), -torch.inf)
        same_b = same_b.masked_fill(~unit_mask_b[:, None], -torch.inf).scatter(2, anchor_rows_b.unsqueeze(-1), -torch.inf)
        denom_a, denom_b = torch.cat((denom_a, same_a), -1), torch.cat((denom_b, same_b), -1)
    if negative_rate_bandwidth is not None:
        if not decoupled:
            raise ValueError('Rate-matched negatives require the decoupled objective')
        if not 0 < negative_rate_bandwidth < float('inf') or not 0 < negative_rate_floor <= 1 or not 0 < negative_rate_min_hz < float('inf'):
            raise ValueError('Invalid rate-matching bandwidth, weight floor, or minimum rate')
        for rates, mask in [(unit_rates_a, unit_mask_a), (unit_rates_b, unit_mask_b)]:
            if rates is None or rates.shape != mask.shape:
                raise ValueError('Rate-matched negatives require fixed rates aligned to each population')
            if not torch.isfinite(rates[mask]).all() or (rates[mask] < 0).any():
                raise ValueError('Rates must be finite and nonnegative')
        rates_a = unit_rates_a.masked_fill(~unit_mask_a, 0)
        rates_b = unit_rates_b.masked_fill(~unit_mask_b, 0)
        candidates_a = torch.cat((rates_b, rates_a), -1) if full_denominator else rates_b
        candidates_b = torch.cat((rates_a, rates_b), -1) if full_denominator else rates_a
        denom_a = rate_matched_denominator(denom_a, rates_a.gather(1, anchor_rows_a), candidates_a,
                                          negative_rate_bandwidth, negative_rate_floor, negative_rate_min_hz)
        denom_b = rate_matched_denominator(denom_b, rates_b.gather(1, anchor_rows_b), candidates_b,
                                          negative_rate_bandwidth, negative_rate_floor, negative_rate_min_hz)
    valid = anchor_mask & positive_a.isfinite() & positive_b.isfinite()
    valid &= denom_a.isfinite().any(-1) & denom_b.isfinite().any(-1)
    # logsumexp(all -inf) has NaN gradients even if its result is masked later.
    denom_a = denom_a.masked_fill(~valid[..., None], 0)
    denom_b = denom_b.masked_fill(~valid[..., None], 0)
    positive_a, positive_b = positive_a.masked_fill(~valid, 0), positive_b.masked_fill(~valid, 0)
    loss_a = -positive_a + denom_a.logsumexp(-1)
    loss_b = -positive_b + denom_b.logsumexp(-1)
    weight = valid.sum()
    normalizer = weight.clamp_min(1)
    per_anchor = (0.5 * (loss_a + loss_b)).masked_fill(~valid, 0)
    if anchor_weights is None:
        loss = per_anchor.sum() / normalizer
    else:
        if anchor_weights.shape != valid.shape:
            raise ValueError('Anchor weights must match the anchor mask')
        weights = anchor_weights.float().masked_fill(~valid, 0)
        loss = (per_anchor * weights).sum() / weights.sum().clamp_min(1)
    accuracy = 0.5 * (
        ((logits_a.argmax(-1) == anchor_rows_b) & valid).sum()
        + ((logits_b.argmax(-1) == anchor_rows_a) & valid).sum()
    ) / normalizer
    chance = 0.5 * (
        (valid / unit_mask_b.sum(1, keepdim=True).clamp_min(1)).sum()
        + (valid / unit_mask_a.sum(1, keepdim=True).clamp_min(1)).sum()
    ) / normalizer
    return loss, accuracy, chance, weight


class NuCLRLoss:
    def __init__(self, temperature=0.15, decoupled=True, full_denominator=True,
                 low_rate_threshold_hz=1.0, low_rate_weight=1.0,
                 negative_rate_bandwidth=None, negative_rate_floor=.05, negative_rate_min_hz=.1):
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature, self.decoupled, self.full_denominator = temperature, decoupled, full_denominator
        if not 0 < low_rate_threshold_hz < float('inf') or not 1 <= low_rate_weight < float('inf'):
            raise ValueError('Low-rate threshold must be positive and weight must be finite and >=1')
        self.low_rate_threshold_hz, self.low_rate_weight = low_rate_threshold_hz, low_rate_weight
        if negative_rate_bandwidth is not None and (
                not decoupled or not 0 < negative_rate_bandwidth < float('inf')
                or not 0 < negative_rate_floor <= 1 or not 0 < negative_rate_min_hz < float('inf')):
            raise ValueError('Rate matching requires DCL, positive bandwidth/minimum rate, and a weight floor in (0, 1]')
        self.negative_rate_bandwidth = negative_rate_bandwidth
        self.negative_rate_floor = negative_rate_floor
        self.negative_rate_min_hz = negative_rate_min_hz

    def __call__(self, output_a, output_b, batch):
        if self.low_rate_weight != 1 and 'anchor_weights' not in batch:
            raise ValueError('Weighted training requires recording-rate anchor weights from the loader')
        loss, accuracy, chance, weight = symmetric_nuclr_loss(
            output_a.projection, output_b.projection,
            batch["anchor_rows_a"], batch["anchor_rows_b"], batch["anchor_mask"],
            output_a.unit_mask, output_b.unit_mask,
            self.temperature, self.decoupled, self.full_denominator,
            anchor_weights=batch.get('anchor_weights') if self.low_rate_weight != 1 else None,
            unit_rates_a=batch.get('unit_rates_a'), unit_rates_b=batch.get('unit_rates_b'),
            negative_rate_bandwidth=self.negative_rate_bandwidth,
            negative_rate_floor=self.negative_rate_floor, negative_rate_min_hz=self.negative_rate_min_hz,
        )
        return loss, {
            "loss": loss.detach().item(), "retrieval_accuracy": accuracy.item(),
            "retrieval_chance": chance.item(), "selection_score": (accuracy - chance).item(),
            "_weight": weight.item(),
        }
