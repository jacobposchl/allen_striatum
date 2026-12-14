"""Shared trial encoder and decoder conditioned on fixed NuCLR neuron features."""
from torch.nn import functional as F

from src.models.pooled_trial_reconstruction import PooledTrialReconstruction


class FrozenIdentityReconstruction(PooledTrialReconstruction):
    def __init__(self, backbone_config, identity_conditioned_pooling=True, **kwargs):
        super().__init__(backbone_config=backbone_config, **kwargs)
        del self.static_head
        del self.backbone.projector
        self.identity_conditioned_pooling = identity_conditioned_pooling
        if not identity_conditioned_pooling:
            # Construct then remove the gate so shared weights retain the same seeded initialization.
            del self.identity_input

    def static_codes(self, pooled_features):
        return F.layer_norm(pooled_features.detach(), (self.backbone.dim,))

    def trial_codes(self, tokens, identities):
        if self.identity_conditioned_pooling:
            return super().trial_codes(tokens, identities)
        population = tokens.mean(1)
        temporal = self.temporal_readout(population).flatten(1)
        return self.state_head(temporal)

    def forward(self, counts, baseline, scale, events, hidden, identities, bin_size):
        tokens, _ = self.encode(counts, baseline, scale, events, hidden, bin_size)
        states = self.trial_codes(tokens, identities)
        return self.predict(identities, states), states
