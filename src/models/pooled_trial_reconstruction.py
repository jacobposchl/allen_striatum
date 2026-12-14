"""Shared NuCLR encoder, pooled neuron identities, and a shared trial bottleneck."""
import torch
from torch import nn
from torch.nn import functional as F

from src.common.checkpoints import build_model, initialize_model


class PooledTrialReconstruction(nn.Module):
    def __init__(self, pretrained=None, state_dim=64, hidden_dim=256, temporal_width=8,
                 *, backbone_config=None):
        super().__init__()
        if (pretrained is None) == (backbone_config is None):
            raise ValueError('Supply either pretrained weights or a fresh backbone configuration')
        self.backbone = build_model(pretrained['config'] if pretrained is not None else backbone_config)
        if pretrained is not None:
            initialize_model(self.backbone, pretrained)
        self.backbone.compact_temporal = True
        self.backbone.attention_chunk_size = 256
        dim, width = self.backbone.dim, self.backbone.bins_per_latent
        self.response_bins = self.backbone.n_latents
        self.mask_input = nn.Linear(width, dim, bias=False)
        self.change_input = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.mask_input.weight)
        nn.init.zeros_(self.change_input.weight)
        self.static_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.identity_input = nn.Linear(dim, dim, bias=False)
        self.temporal_readout = nn.Linear(dim, temporal_width)
        self.state_head = nn.Sequential(
            nn.Linear(self.response_bins * temporal_width, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, state_dim), nn.LayerNorm(state_dim))
        self.decoder = nn.Sequential(
            nn.Linear(dim + state_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, self.response_bins))

    def encode(self, counts, baseline, scale, events, hidden, bin_size):
        """Hidden counts are removed before every temporal/population operation."""
        backbone = self.backbone
        batch, neurons, time = counts.shape
        if time != backbone.time_bins or hidden.shape != (batch, neurons, self.response_bins):
            raise ValueError('Spike/mask dimensions do not match the encoder')
        fine_hidden = hidden.repeat_interleave(backbone.bins_per_latent, -1)
        visible_counts = counts.masked_fill(fine_hidden, 0)
        changes = ((visible_counts / bin_size - baseline[..., None]) / scale[None, :, None])
        changes = torch.asinh(changes).masked_fill(fine_hidden, 0)
        shape = (batch, neurons, self.response_bins, backbone.bins_per_latent)
        tokens = backbone.read_in(torch.log1p(visible_counts).reshape(shape)) + backbone.position
        tokens = tokens + self.change_input(changes.reshape(shape))
        tokens = tokens + self.mask_input(fine_hidden.float().reshape(shape))
        bout = events.reshape(batch, 2, self.response_bins, backbone.bins_per_latent)
        tokens = tokens + backbone.bout_read_in(bout.permute(0, 2, 1, 3).flatten(-2))[:, None]
        valid = torch.ones((batch, neurons), dtype=torch.bool, device=counts.device)
        tokens = backbone._apply_temporal(backbone.temporal_before, tokens, valid)
        population = tokens.permute(0, 2, 1, 3).flatten(0, 1)
        population = backbone._apply_block(backbone.population, population)
        tokens = population.reshape(batch, self.response_bins, neurons, backbone.dim).permute(0, 2, 1, 3)
        tokens = backbone._apply_temporal(backbone.temporal_after, tokens, valid)
        tokens = backbone.norm(tokens)
        windows = backbone.norm(tokens.mean(-2))
        return tokens, windows

    def static_codes(self, pooled_features):
        return self.static_head(pooled_features)

    def trial_codes(self, tokens, identities):
        # Identity-dependent weighting preserves neuron assignment while pooling units.
        weights = torch.sigmoid(self.identity_input(identities))[None, :, None]
        population = (tokens * weights).mean(1)
        temporal = self.temporal_readout(population).flatten(1)
        return self.state_head(temporal)

    def decode(self, identities, states):
        """Signed, baseline-relative response in fixed per-neuron scale units."""
        return self.decoder(torch.cat((identities, states), dim=-1))

    def predict(self, identities, states):
        return self.decode(identities[None].expand(len(states), -1, -1),
                           states[:, None].expand(-1, len(identities), -1))

    def forward(self, counts, baseline, scale, events, hidden, pooled_features, bin_size):
        tokens, windows = self.encode(counts, baseline, scale, events, hidden, bin_size)
        identities = self.static_codes(pooled_features)
        states = self.trial_codes(tokens, identities)
        projection = F.normalize(self.backbone.projector(windows), dim=-1)
        return self.predict(identities, states), identities, states, projection
