"""Learned static neuron identities with a masked population trial encoder."""
from torch import nn
from torch.nn import functional as F

from src.models.pooled_trial_reconstruction import PooledTrialReconstruction


class LearnedNeuronTrialReconstruction(PooledTrialReconstruction):
    def __init__(self, num_units, backbone_config, **kwargs):
        if num_units < 1:
            raise ValueError('At least one recorded neuron is required')
        super().__init__(backbone_config=backbone_config, **kwargs)
        del self.static_head
        del self.backbone.projector
        self.neuron_codes = nn.Embedding(num_units, self.backbone.dim)
        nn.init.normal_(self.neuron_codes.weight, std=.1)

    def static_codes(self, unit_indices):
        codes = self.neuron_codes(unit_indices)
        return F.layer_norm(codes, (self.backbone.dim,))

    def forward(self, counts, baseline, scale, events, hidden, unit_indices, bin_size):
        tokens, _ = self.encode(counts, baseline, scale, events, hidden, bin_size)
        identities = self.static_codes(unit_indices)
        states = self.trial_codes(tokens, identities)
        return self.predict(identities, states), identities, states
