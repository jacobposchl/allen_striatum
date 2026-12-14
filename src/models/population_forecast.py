"""Population forecasting variant from nuclr-neuron-matching.

Retains the local NuCLR backbone and the source model's exact pooling, identity
projection, state encoder, and Poisson decoder. No behavior enters the network.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.models.nuclr import NuCLR, NuCLROutput


class StateConditionedForecast(nn.Module):
    def __init__(self, dim, state_dim, forecast_bins):
        super().__init__()
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, state_dim), nn.GELU(), nn.LayerNorm(state_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dim + state_dim, dim), nn.GELU(), nn.Linear(dim, forecast_bins),
        )

    def forward(self, identity, state):
        return F.softplus(self.decoder(torch.cat((identity, state), dim=-1))) + 1e-6


@dataclass(frozen=True)
class PopulationForecastOutput(NuCLROutput):
    population_state: torch.Tensor


class PopulationForecastNuCLR(NuCLR):
    def __init__(self, *, forecast_bins=50, forecast_state_dim=32, **kwargs):
        super().__init__(**kwargs)
        if forecast_bins < 1 or forecast_state_dim < 2:
            raise ValueError('Forecast bins must be positive and state dimension at least two')
        self.forecast_bins = forecast_bins
        with torch.random.fork_rng(devices=[]):
            self.forecaster = StateConditionedForecast(self.dim, forecast_state_dim, forecast_bins)

    def forward(self, window, unit_mask=None):
        output = super().forward(window, unit_mask)
        normalized = self.norm(output.latents[..., -1, :])
        normalized = normalized.masked_fill(~output.unit_mask[..., None], 0)
        pooled = normalized.sum(-2) / output.unit_mask.sum(-1, keepdim=True)
        state = self.forecaster.state_encoder(pooled)
        return PopulationForecastOutput(output.latents, output.embedding, output.projection,
                                        output.unit_mask, state)


def poisson_nll(rates, counts):
    """Exact per-neuron, per-bin Poisson NLL, including zero counts."""
    return rates - counts * rates.log() + torch.lgamma(counts + 1)
