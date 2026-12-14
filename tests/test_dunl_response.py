"""Check reference equivalence, hidden-bin isolation, and learnable Poisson kernels."""
from pathlib import Path
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch

from src.models.dunl_response import load_reference, make_model, masked_encode, predict


class DUNLResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.cfg = OmegaConf.load(root/'src/configs/dunl_responses.yaml')
        path = root/cls.cfg.reference_root/'model.py'
        if not path.exists():
            raise unittest.SkipTest('Pinned DUNL reference source is not cached')
        cls.reference = load_reference(path, cls.cfg.reference_sha256)
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(2)
        self.model = make_model(self.reference, 4, 11, .1, self.cfg, 'cpu')
        self.y = torch.poisson(torch.full((3, 1, 40), .4))

    def test_matches_reference_fista_without_mask_adaptations(self):
        baseline = self.y.mean(dim=-1, keepdim=True).log()
        code, _ = self.model.encode_fista(self.y, baseline)
        log_rate, actual = masked_encode(self.model, self.y, torch.ones_like(self.y), baseline,
                                         pad=False, adaptive_step=False)
        # The reference computes momentum in float32; Python scalars accumulate
        # slightly different roundoff over 100 accelerated iterations.
        torch.testing.assert_close(actual, code, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(log_rate, self.model.decode(code, baseline), rtol=1e-4, atol=1e-5)

    def test_masked_counts_do_not_affect_prediction_or_baseline(self):
        observed = torch.ones_like(self.y)
        observed[..., 10:25] = 0
        original, _ = predict(self.model, self.y, observed)
        corrupted = self.y.clone()
        corrupted[..., 10:25] = torch.nan
        actual, _ = predict(self.model, corrupted, observed)
        torch.testing.assert_close(actual, original, rtol=0, atol=0)

    def test_backward_reaches_shared_dictionary_and_rates_are_positive(self):
        log_rate, _ = predict(self.model, self.y, torch.ones_like(self.y))
        loss = (log_rate.exp()-self.y*log_rate).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.H.grad).all())
        self.assertGreater(float(self.model.H.grad.norm()), 0.)
        self.assertTrue((log_rate.exp() > 0).all())
        self.assertEqual(log_rate.shape, self.y.shape)

    def test_silent_trial_is_finite(self):
        y = torch.zeros_like(self.y)
        result, _ = predict(self.model, y, torch.ones_like(y))
        self.assertTrue(torch.isfinite(result).all())
        np.testing.assert_allclose(result.detach().exp().numpy(), 1e-4, rtol=1e-5)

    def test_high_count_inference_stays_below_intensity_ceiling(self):
        model = make_model(self.reference, 8, 41, .1, self.cfg, 'cpu')
        y = torch.poisson(torch.full((3, 1, 110), 4.))
        observed = torch.ones_like(y)
        observed[..., 40:49] = 0
        log_rate, _ = predict(model, y, observed)
        self.assertTrue(torch.isfinite(log_rate).all())
        self.assertLess(float(log_rate.detach().max()), 5.)

    def test_time_varying_background_preserves_mask_isolation(self):
        observed = torch.ones_like(self.y)
        observed[..., 10:25] = 0
        background = torch.linspace(.1, .5, 40)[None, None].expand_as(self.y)
        original, _ = predict(self.model, self.y, observed, background)
        corrupted = self.y.clone()
        corrupted[..., 10:25] = 10000
        actual, _ = predict(self.model, corrupted, observed, background)
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        self.assertEqual(actual.shape, self.y.shape)


if __name__ == '__main__':
    unittest.main()
