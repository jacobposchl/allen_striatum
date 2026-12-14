"""Search-only trial bank and live, cross-session donor reconstruction steps."""
import numpy as np
import torch
from torch.nn import functional as F

from src.experiments.reconstruction.pooled_evaluate import get_batch
from src.training.pooled_geometry import masked_error
from src.training.global_neighbor_reconstruction import (
    cross_session_candidates, neuron_donor_loss, trial_donor_loss)


@torch.no_grad()
def refresh_trial_bank(model, records, means, cfg):
    model.eval()
    bank, references = [], []
    for key, record in records.items():
        identity = F.layer_norm(means[key].detach(), (model.backbone.dim,))
        for start in range(0, len(record['trials']), cfg.evaluation_batch_size):
            rows = torch.arange(start, min(start+cfg.evaluation_batch_size, len(record['trials'])))
            with torch.autocast(cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
                _, states = model(*get_batch(record, rows, cfg.device),
                    record['diagnostic_mask'][rows].to(cfg.device), identity, cfg.data.bin_size_s)
            bank.append(states.float())
            references.extend((key, int(row)) for row in rows)
    model.train()
    return torch.cat(bank), references


def neighbor_step(model, records, means, masks, bank, trial_refs, anchor_key, rows, cfg, rng):
    """Only bank values are detached; retrieved trials are re-encoded with gradients."""
    options = cfg.neighbors
    identities = {key: F.layer_norm(value, (model.backbone.dim,)) for key, value in means.items()}
    record = records[anchor_key]
    hidden = masks[anchor_key][rows].to(cfg.device)
    targets = record['targets'][rows].to(cfg.device)
    weights = record['weights'][rows].to(cfg.device)
    prediction, anchor_states = model(*get_batch(record, rows, cfg.device), hidden,
                                      identities[anchor_key], cfg.data.bin_size_s)
    own_terms = [masked_error(prediction, targets, hidden, weights)*len(rows)]
    own_count = len(rows)
    neuron_refs = [(key, unit) for key, values in identities.items() for unit in range(len(values))]
    neuron_sessions = np.array([key for key, _ in neuron_refs])
    all_identities = torch.cat(list(identities.values()))
    selected_units = np.sort(rng.choice(len(record['units']),
        min(options.anchor_neurons, len(record['units'])), replace=False))
    neuron_indices = cross_session_candidates(identities[anchor_key][selected_units], all_identities,
        neuron_sessions, anchor_key, rng, options.nearest, options.random)
    selected_trials = np.sort(rng.choice(len(rows), min(options.anchor_trials, len(rows)), replace=False))
    trial_sessions = np.array([key for key, _ in trial_refs])
    trial_indices = cross_session_candidates(anchor_states[selected_trials], bank,
        trial_sessions, anchor_key, rng, options.nearest, options.random)
    requested = {}
    for index in trial_indices.ravel():
        key, row = trial_refs[index]
        requested.setdefault(key, set()).add(row)
    # Every neuron-donor session gets an own-activity example too, even when none
    # of the retrieved trial donors came from that session.
    for index in neuron_indices.ravel():
        key, unit = neuron_refs[index]
        if key not in requested:
            requested[key] = {int(rng.integers(len(records[key]['trials'])))}
    live_states, encoded = {}, {anchor_key: (rows, anchor_states)}
    for key, chosen in requested.items():
        donor_rows = torch.tensor(sorted(chosen))
        donor = records[key]
        donor_hidden = masks[key][donor_rows].to(cfg.device)
        donor_prediction, states = model(*get_batch(donor, donor_rows, cfg.device), donor_hidden,
                                         identities[key], cfg.data.bin_size_s)
        own_terms.append(masked_error(donor_prediction, donor['targets'][donor_rows].to(cfg.device),
            donor_hidden, donor['weights'][donor_rows].to(cfg.device))*len(donor_rows))
        own_count += len(donor_rows)
        encoded[key] = (donor_rows, states)
        for i, row in enumerate(donor_rows.tolist()):
            live_states[key, row] = states[i]
    donor_states = torch.stack([live_states[trial_refs[index]] for index in trial_indices.ravel()])
    donor_states = donor_states.reshape(*trial_indices.shape, -1)
    donor_codes = all_identities[torch.as_tensor(neuron_indices, device=cfg.device)]
    neuron_loss, neuron_weights = neuron_donor_loss(model, donor_codes, anchor_states,
        targets[:, selected_units], hidden[:, selected_units], weights, options.temperature)
    trial_loss, trial_weights = trial_donor_loss(model, identities[anchor_key], donor_states,
        targets[selected_trials], hidden[selected_trials], options.temperature)
    reconstruction = sum(own_terms)/own_count
    stats = dict(own_trials=own_count, neuron_donors=neuron_indices.size,
                 trial_donors=trial_indices.size, donor_sessions=len(requested),
                 neuron_effective_neighbors=float((1/neuron_weights.square().sum(-1)).mean()),
                 trial_effective_neighbors=float((1/trial_weights.square().sum(-1)).mean()))
    return reconstruction, neuron_loss, trial_loss, encoded, stats, (donor_codes, donor_states)
