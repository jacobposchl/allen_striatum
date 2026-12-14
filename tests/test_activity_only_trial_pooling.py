"""Activity-only pooling removes the identity path while retaining decoder gradients."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from omegaconf import OmegaConf
from src.models.frozen_identity_reconstruction import FrozenIdentityReconstruction


def test_identity_independence_and_matched_initialization():
    cfg=OmegaConf.create(dict(model=dict(dim=8,heads=2,bins_per_latent=5,dropout=0.,use_bout_events=True),
                             sampling=dict(duration=.4,bin_size=.02)))
    torch.manual_seed(17)
    previous=FrozenIdentityReconstruction(cfg,state_dim=4,hidden_dim=16,temporal_width=2).eval()
    torch.manual_seed(17)
    model=FrozenIdentityReconstruction(cfg,state_dim=4,hidden_dim=16,temporal_width=2,identity_conditioned_pooling=False).eval()
    assert not hasattr(model,'identity_input')
    assert set(previous.state_dict())-set(model.state_dict()) == {'identity_input.weight'}
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,previous.state_dict()[key],rtol=0,atol=0)
    identities=torch.randn(3,8,requires_grad=True)
    other=torch.randn(3,8,requires_grad=True)*3
    counts=torch.rand(2,3,20)
    baseline,scale,events=torch.ones(2,3),torch.ones(3),torch.zeros(2,2,20)
    hidden=torch.zeros(2,3,4,dtype=torch.bool); hidden[...,1]=True
    prediction,state=model(counts,baseline,scale,events,hidden,identities,.02)
    changed_prediction,changed_state=model(counts,baseline,scale,events,hidden,other,.02)
    torch.testing.assert_close(state,changed_state,rtol=0,atol=0)
    assert not torch.equal(prediction,changed_prediction)
    assert torch.autograd.grad(state.square().mean(),identities,allow_unused=True,retain_graph=True)[0] is None
    assert torch.autograd.grad(prediction.square().mean(),identities,retain_graph=True)[0].norm()>0
    prediction.square().mean().backward()
    assert model.state_head[0].weight.grad.norm()>0
    changed=counts.clone(); changed[...,5:10]=1000
    _,masked_state=model(changed,baseline,scale,events,hidden,identities,.02)
    torch.testing.assert_close(masked_state,state,rtol=0,atol=0)
    with torch.no_grad():
        tokens,_=model.encode(counts,baseline,scale,events,hidden,.02)
        expected=model.state_head(model.temporal_readout(tokens.mean(1)).flatten(1))
        torch.testing.assert_close(expected,state,rtol=0,atol=0)
        _,permuted=model(counts[:,[2,0,1]],baseline[:,[2,0,1]],scale[[2,0,1]],events,
                         hidden[:,[2,0,1]],identities[[2,0,1]],.02)
        torch.testing.assert_close(permuted,state,rtol=1e-5,atol=1e-6)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    test_identity_independence_and_matched_initialization()
    print('Passed: identity-independent trial states, decoder identity gradients, matched shared initialization, masked-count isolation and permutation invariance.')
