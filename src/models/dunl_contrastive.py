"""Population-aware neuron encoder for frozen, time-resolved DUNL contributions."""
import torch
from torch import nn
from torch.nn import functional as F


class DUNLContrastive(nn.Module):
    def __init__(self, cfg, time_bins=110):
        super().__init__()
        self.bins = cfg.bins_per_token
        self.read_in = nn.Linear(cfg.channels*self.bins, cfg.dimension)
        self.position = nn.Parameter(torch.randn(time_bins//self.bins, cfg.dimension)*.02)
        self.temporal_before = self.block(cfg)
        self.population = self.block(cfg)
        self.temporal_after = self.block(cfg)
        self.norm = nn.LayerNorm(cfg.dimension)
        self.projector = nn.Sequential(nn.Linear(cfg.dimension, cfg.dimension), nn.GELU(),
            nn.Linear(cfg.dimension, cfg.projection_dimension))

    @staticmethod
    def block(cfg):
        return nn.TransformerEncoderLayer(cfg.dimension, cfg.heads, 4*cfg.dimension,
            cfg.dropout, activation='gelu', batch_first=True, norm_first=True)

    def forward(self, values, mask):
        batch, neurons, channels, times = values.shape
        tokens = values.reshape(batch, neurons, channels, times//self.bins, self.bins)
        tokens = tokens.permute(0, 1, 3, 2, 4).flatten(-2)
        hidden = self.read_in(tokens)+self.position
        real = self.temporal_before(hidden[mask])
        hidden = torch.zeros_like(hidden).index_put((mask,), real)
        population = hidden.permute(0, 2, 1, 3).flatten(0, 1)
        padding = (~mask)[:, None].expand(-1, times//self.bins, -1).flatten(0, 1)
        population = self.population(population, src_key_padding_mask=padding)
        hidden = population.reshape(batch, times//self.bins, neurons, -1).transpose(1, 2)
        real = self.temporal_after(hidden[mask])
        embedding = values.new_zeros(batch, neurons, real.shape[-1])
        embedding[mask] = self.norm(real).mean(1)
        projection = F.normalize(self.projector(embedding), dim=-1)
        return embedding, projection


def identity_loss(first, second, mask, temperature):
    logits = first @ second.transpose(1, 2)/temperature
    # Corresponding neurons occupy the same slots; the encoder has no neuron positional code.
    labels = torch.arange(mask.shape[1], device=mask.device)[None].expand_as(mask)
    forward = logits.masked_fill(~mask[:, None], -1e4)
    backward = logits.transpose(1, 2).masked_fill(~mask[:, None], -1e4)
    loss = .5*(F.cross_entropy(forward[mask], labels[mask])+F.cross_entropy(backward[mask], labels[mask]))
    accuracy = .5*((forward.argmax(-1)[mask] == labels[mask]).float().mean()
        +(backward.argmax(-1)[mask] == labels[mask]).float().mean())
    return loss, accuracy
