"""Shared population state and an activity-derived state for each neuron and trial."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.trial_reconstruction import TrialReconstruction


class LocalTrialReconstruction(TrialReconstruction):
    def __init__(self, *, state_dim=32, local_dim=8, local_token_dim=8, **kwargs):
        if local_dim < 2 or local_token_dim < 1:
            raise ValueError('Local state needs >=2 dimensions and positive token width')
        super().__init__(state_dim=state_dim, **kwargs)
        self.local_readout = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, local_token_dim), nn.GELU())
        self.local_encoder = nn.Sequential(
            nn.Linear(self.n_latents * local_token_dim + self.dim + state_dim, self.dim), nn.GELU(),
            nn.Linear(self.dim, local_dim), nn.LayerNorm(local_dim))
        self.decoder = nn.Sequential(nn.Linear(self.dim + state_dim + local_dim, self.dim), nn.GELU(),
                                     nn.Linear(self.dim, self.time_bins))

    def encode_components(self, counts, identities, unit_mask):
        tokens = self.encode_neuron_tokens(counts, identities, unit_mask)
        # Retain temporal ordering; these features cannot directly access other neurons.
        features = self.local_readout(tokens).flatten(-2).masked_fill(~unit_mask[..., None], 0)
        population = self.pool_state(self.encode_population_tokens(tokens, unit_mask), unit_mask)
        return population, features

    def condition_local(self, features, identities, states):
        return self.local_encoder(torch.cat([features, identities.detach(), states], dim=-1))

    def decode(self, identities, states, local_codes):
        return F.softplus(self.decoder(torch.cat([identities.detach(), states, local_codes], dim=-1))) + 1e-6

    def forward(self, counts, identities, unit_mask):
        states, features = self.encode_components(counts, identities, unit_mask)
        identity = identities.detach().masked_fill(~unit_mask[..., None], 0)
        expanded = states[:, None].expand(-1, counts.shape[1], -1)
        local = self.condition_local(features, identity, expanded).masked_fill(~unit_mask[..., None], 0)
        return states, local, self.decode(identity, expanded, local), features
