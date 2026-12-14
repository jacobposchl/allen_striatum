"""Check additive component accounting and protection against recording confounds."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import torch

from src.models.dunl_response import load_reference, make_model, predict
from src.experiments.responses.dunl_kernel_occupancy import kernel_contributions
from src.experiments.responses.dunl_kernel_occupancy_stats import matched_usage


class KernelOccupancyTests(unittest.TestCase):
    def test_components_sum_to_fitted_log_rate(self):
        root = Path(__file__).resolve().parents[1]
        cfg = OmegaConf.load(root/'src/configs/dunl_interleaved_search.yaml')
        cfg.unrolling_steps = 10
        reference = load_reference(root/cfg.reference_root/'model.py', cfg.reference_sha256)
        torch.set_num_threads(2)
        torch.manual_seed(0)
        model = make_model(reference, 3, 11, .4, cfg, 'cpu')
        counts = torch.poisson(torch.full((7, 1, 50), .5))
        background = torch.full_like(counts, .4)
        fitted, code = predict(model, counts, torch.ones_like(counts), background)
        baseline, _ = predict(model, counts, torch.ones_like(counts), background, background_only=True)
        components = kernel_contributions(model, code)
        self.assertEqual(components.shape, (7, 3, 50))
        torch.testing.assert_close(fitted, (baseline+components.sum(dim=1, keepdim=True)).clamp(-12, 5))

    def test_recording_imbalance_does_not_create_a_group_effect(self):
        units = pd.DataFrame(dict(animal=[1]*16, recording_file=['a']*8+['b']*8,
            ccf_acronym=['CP']*16, label=['D1']*7+['D2']+['D1']+['D2']*7,
            mean_rate_hz=[2.]*16))
        values = np.array([[.9, .1]]*8+[[.1, .9]]*8)
        cfg = OmegaConf.create(dict(permutations=999, seed=0, rate_bins=3))
        result, global_, _, _ = matched_usage(units, values, 'label', 'D1', 'D2', 'ccf_acronym', cfg)
        np.testing.assert_allclose(result.difference_pp, 0, atol=1e-12)
        self.assertEqual(global_['permutation_p'], 1.)

    def test_planted_effect_and_equal_animal_weighting(self):
        units = pd.DataFrame(dict(animal=[1]*40+[2]*20, recording_file=['a']*40+['b']*20,
            ccf_acronym=['CP']*60, label=['D1']*20+['D2']*20+['D1']*10+['D2']*10,
            mean_rate_hz=[2.]*60))
        values = np.array([[.8, .2]]*20+[[.2, .8]]*20+[[.5, .5]]*20)
        cfg = OmegaConf.create(dict(permutations=999, seed=0, rate_bins=3))
        result, global_, _, _ = matched_usage(units, values, 'label', 'D1', 'D2', 'ccf_acronym', cfg, True)
        np.testing.assert_allclose(result.difference_pp, [30., -30.], atol=1e-12)
        self.assertLess(global_['permutation_p'], .01)
        self.assertEqual(global_['animals'], 2)


if __name__ == '__main__':
    unittest.main()
