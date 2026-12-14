"""A trial population bottleneck conditioned on frozen session neuron embeddings."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.nuclr import NuCLR


class TrialReconstruction(NuCLR):
    def __init__(self, *, state_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.projector = nn.Identity()
        self.identity_input = nn.Linear(self.dim, self.dim, bias=False)
        self.state_encoder = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, state_dim),
                                           nn.GELU(), nn.LayerNorm(state_dim))
        self.decoder = nn.Sequential(nn.Linear(self.dim + state_dim, self.dim), nn.GELU(),
                                     nn.Linear(self.dim, self.time_bins))

    def encode_neuron_tokens(self, counts, identities, unit_mask):
        """Temporal features for each neuron, before any cross-neuron attention."""
        if counts.ndim != 3 or counts.shape[-1] != self.time_bins:
            raise ValueError(f'Expected [batch, neurons, {self.time_bins}] counts')
        if identities.shape != (*counts.shape[:2], self.dim) or unit_mask.shape != counts.shape[:2]:
            raise ValueError('Identity and unit masks must match the spike population')
        if unit_mask.dtype != torch.bool or not unit_mask.any(-1).all():
            raise ValueError('Every window requires at least one real unit')
        counts = counts.masked_fill(~unit_mask[..., None], 0)
        identities = identities.detach().masked_fill(~unit_mask[..., None], 0)
        batch, neurons, _ = counts.shape
        tokens = counts.reshape(batch, neurons, self.n_latents, self.bins_per_latent)
        tokens = self.read_in(torch.log1p(tokens.float())) + self.position
        tokens = tokens + self.identity_input(identities)[..., None, :]
        return self._apply_temporal(self.temporal_before, tokens, unit_mask)

    def encode_population_tokens(self, tokens, unit_mask):
        batch, neurons = tokens.shape[:2]
        population = tokens.permute(0, 2, 1, 3).flatten(0, 1)
        padding = (~unit_mask)[:, None].expand(-1, self.n_latents, -1).flatten(0, 1)
        population = self._apply_block(self.population, population, src_key_padding_mask=padding)
        tokens = population.reshape(batch, self.n_latents, neurons, self.dim).permute(0, 2, 1, 3)
        tokens = self._apply_temporal(self.temporal_after, tokens, unit_mask)
        return self.norm(tokens).masked_fill(~unit_mask[..., None, None], 0)

    def pool_state(self, tokens, unit_mask):
        pooled = tokens.sum((1, 2)) / (unit_mask.sum(1, keepdim=True) * self.n_latents)
        return self.state_encoder(pooled)

    def encode_state(self, counts, identities, unit_mask):
        """Encode a full observed window; identity conditioning preserves neuron assignment."""
        tokens = self.encode_neuron_tokens(counts, identities, unit_mask)
        return self.pool_state(self.encode_population_tokens(tokens, unit_mask), unit_mask)

    def decode(self, identities, states):
        """Expected counts per cue-relative 20-ms bin, not spikes per second."""
        return F.softplus(self.decoder(torch.cat([identities.detach(), states], dim=-1))) + 1e-6

    def forward(self, counts, identities, unit_mask):
        state = self.encode_state(counts, identities, unit_mask)
        reconstructed = self.decode(identities, state[:, None].expand(-1, counts.shape[1], -1))
        return state, reconstructed
