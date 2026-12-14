"""Static learned neuron response codes; population state is the only trial-varying input."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.trial_reconstruction import TrialReconstruction


class StaticNeuronReconstruction(TrialReconstruction):
    def __init__(self, *, num_units, code_dim=8, response_dim=32, state_dim=32, **kwargs):
        if min(num_units, code_dim, response_dim) < 1:
            raise ValueError('Neuron count and response-code dimensions must be positive')
        super().__init__(state_dim=state_dim, **kwargs)
        del self.decoder
        self.neuron_codes = nn.Embedding(num_units, code_dim)
        nn.init.normal_(self.neuron_codes.weight, std=.05)
        self.state_features = nn.Sequential(nn.Linear(state_dim, self.dim), nn.GELU(),
                                            nn.Linear(self.dim, response_dim))
        self.neuron_gain = nn.Linear(self.dim + code_dim, response_dim)
        self.baseline_decoder = nn.Sequential(nn.Linear(self.dim + code_dim, self.dim), nn.GELU(),
                                              nn.Linear(self.dim, self.time_bins))
        self.response_decoder = nn.Sequential(nn.Linear(response_dim, self.dim), nn.GELU(),
                                              nn.Linear(self.dim, self.time_bins, bias=False))

    def condition_response(self, identities, codes, states):
        """Neuron-specific state coordinates, with no access to trial-local activity."""
        static = torch.cat([identities.detach(), codes], dim=-1)
        return (1 + self.neuron_gain(static)) * self.state_features(states)

    def decode_response(self, identities, codes, responses):
        static = torch.cat([identities.detach(), codes], dim=-1)
        logits = self.baseline_decoder(static) + self.response_decoder(responses)
        return F.softplus(logits) + 1e-6

    def decode(self, identities, codes, states):
        return self.decode_response(identities, codes, self.condition_response(identities, codes, states))

    def forward(self, counts, identities, unit_indices, unit_mask, *, state_override=None):
        if unit_indices.shape != unit_mask.shape or unit_indices.dtype != torch.long:
            raise ValueError('Neuron indices must be long tensors matching the identity mask')
        state = self.encode_state(counts, identities, unit_mask) if state_override is None else state_override
        identity = identities.detach().masked_fill(~unit_mask[..., None], 0)
        codes = self.neuron_codes(unit_indices.masked_fill(~unit_mask, 0)).masked_fill(~unit_mask[..., None], 0)
        responses = self.condition_response(identity, codes, state[:, None].expand(-1, counts.shape[1], -1))
        responses = responses.masked_fill(~unit_mask[..., None], 0)
        return state, responses, self.decode_response(identity, codes, responses)
