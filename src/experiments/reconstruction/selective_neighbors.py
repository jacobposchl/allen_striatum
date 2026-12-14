"""Calibrate neuron substitutions on separate trials, then focus reconstruction."""
import numpy as np
import torch
from torch.nn import functional as F

from src.experiments.reconstruction.pooled_evaluate import get_batch
from src.training.selective_neighbors import prediction_errors, evidence_gates, selective_loss


def calibration_rows(record, training_rows, count, rng, duration):
    times = record['trials'].onset_s.to_numpy()
    available = np.flatnonzero((np.abs(times[:, None]-times[training_rows.numpy()][None]) >= duration).all(1))
    chosen = []
    for row in rng.permutation(available):
        if not chosen or (np.abs(times[row]-times[chosen]) >= duration).all():
            chosen.append(int(row))
        if len(chosen) == count:
            return torch.tensor(chosen)
    raise ValueError('Insufficient nonoverlapping calibration trials')


def calibrated_neuron_loss(model, record, identity, donor_codes, selected_units, valid,
                           anchor_states, targets, hidden, weights, rows, masks, cfg, rng, epoch):
    options = cfg.selective
    codes = identity[selected_units, None]
    own_errors = prediction_errors(model, codes, anchor_states, targets, hidden).squeeze(-1)
    donor_errors = prediction_errors(model, donor_codes, anchor_states, targets, hidden)
    stats = dict(focus_fraction=0., sharing_fraction=0., distinct_fraction=0.,
                 valid_neighbor_fraction=float(valid.float().mean()), mean_extra_weight=0.)
    if epoch <= options.warmup_epochs:
        return (own_errors.sum()+donor_errors.sum())*0, stats
    calibration = calibration_rows(record, rows, options.calibration_trials, rng,
                                   cfg.data.response_stop_s-cfg.data.response_start_s)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        mask = masks[calibration].to(cfg.device)
        target = record['targets'][calibration].to(cfg.device)
        _, states = model(*get_batch(record, calibration, cfg.device), mask,
                          identity.detach(), cfg.data.bin_size_s)
        target, mask = target[:, selected_units], mask[:, selected_units]
        own = prediction_errors(model, codes.detach(), states, target, mask).squeeze(-1)
        donor = prediction_errors(model, donor_codes.detach(), states, target, mask)
        zero = (target.square()*mask).sum(-1)/mask.sum(-1).clamp_min(1)
        focus, share, distinct = evidence_gates(own, donor, zero, valid, options)
    model.train(was_training)
    focused, shared = selective_loss(own_errors, donor_errors, weights, focus, share)
    stats.update(focus_fraction=float((focus > 0).float().mean()),
        sharing_fraction=float(share.float().mean()), distinct_fraction=float(distinct.float().mean()),
        mean_extra_weight=float(focus.mean()), focus_loss=float(focused.detach()),
        sharing_loss=float(shared.detach()))
    # Focus improves the recipient's own reconstruction; it never rewards damaging a donor.
    return focused + options.sharing_weight*shared, stats
