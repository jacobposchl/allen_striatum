"""Checkpoint continuation preserves optimizer moments and the next random update."""
import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from omegaconf import OmegaConf
from src.experiments.reconstruction.selective_resume import restore_training_state, validate_resume_config


def test_resume():
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.25))
    encoder = torch.nn.Linear(2, 3)
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    identity_opt = torch.optim.AdamW(encoder.parameters(), lr=.02)
    def update(m, e, o, io):
        o.zero_grad(); io.zero_grad()
        m(e(torch.randn(8, 2))).square().mean().backward()
        o.step(); io.step()
    update(model, encoder, opt, identity_opt)
    cfg = dict(epochs=1, steps_per_epoch=1, output='old', optimizer=dict(learning_rate=.01))
    saved = copy.deepcopy(dict(epoch=1, model=model.state_dict(), identity_model=encoder.state_dict(),
        optimizer=opt.state_dict(), identity_optimizer=identity_opt.state_dict(), config=cfg,
        torch_rng_state=torch.get_rng_state(), cuda_rng_states=[], identity_config={},
        history=[], data_fingerprint='test'))
    continued = OmegaConf.create(dict(cfg, epochs=2, output='new'))
    validate_resume_config(continued, saved)
    continued.optimizer.learning_rate = .1
    try:
        validate_resume_config(continued, saved)
    except ValueError:
        pass
    else:
        raise AssertionError('Changed learning rate was accepted')
    update(model, encoder, opt, identity_opt)
    expected_rng = torch.get_rng_state()
    new_model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.25))
    new_encoder = torch.nn.Linear(2, 3)
    new_opt = torch.optim.AdamW(new_model.parameters())
    new_identity_opt = torch.optim.AdamW(new_encoder.parameters())
    restore_training_state(saved, new_model, new_encoder, new_opt, new_identity_opt, 'cpu')
    update(new_model, new_encoder, new_opt, new_identity_opt)
    for a, b in [(model, new_model), (encoder, new_encoder)]:
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
    assert torch.equal(expected_rng, torch.get_rng_state())
    print('PASS: both optimizers and RNG reproduce the exact next update; changed objective settings rejected.')


if __name__ == '__main__':
    test_resume()
