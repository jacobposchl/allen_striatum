"""Check split isolation, memory partitioning, and exact training recovery."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

from src.experiments.responses.dunl_interleaved_search import interleaved_split
from src.experiments.responses.dunl_search_fit import backward_batch, fit_candidate, save_checkpoint
from src.models.dunl_response import load_reference, make_model


class InterleavedSplitTests(unittest.TestCase):
    def test_balanced_local_blocks_and_disjoint_absolute_time(self):
        cues = np.arange(1000)*2.
        split, assigned, blocks = interleaved_split(cues, [-3., 5.], 20, 2719)
        for start in range(0, 50, 5):
            labels = [assigned[blocks == block][0] for block in range(start, start+5)]
            self.assertEqual(labels.count('train'), 3)
            self.assertEqual(labels.count('validation'), 1)
            self.assertEqual(labels.count('test'), 1)
        for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            distance = np.abs(cues[split == left, None]-cues[None, split == right])
            self.assertGreaterEqual(distance.min(), 8.)
        self.assertTrue(np.any(split == 'purged'))

    def test_repeatable_partition_with_tail(self):
        cues = np.arange(1071)*15.
        a = interleaved_split(cues, [-3., 5.], 20, 2719)
        b = interleaved_split(cues, [-3., 5.], 20, 2719)
        c = interleaved_split(cues, [-3., 5.], 20, 2720)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.array_equal(a[0], c[0]))
        self.assertFalse(np.any(a[0] == 'purged'))
        self.assertAlmostEqual(np.mean(a[0] == 'train'), .6, delta=.03)


class SearchFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.cfg = OmegaConf.load(root/'src/configs/dunl_interleaved_search.yaml')
        cls.reference = load_reference(root/cls.cfg.reference_root/'model.py', cls.cfg.reference_sha256)
        cls.cfg.batch_size = 7
        cls.cfg.trials_per_unit_per_epoch = 7
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.data = dict(counts=torch.poisson(torch.full((14, 1, 30), .5)),
                         unit=np.repeat(np.arange(2), 7), rows=[np.arange(7), np.arange(7, 14)],
                         background=torch.full((2, 1, 30), .5))
        target = np.zeros(30, dtype=bool)
        target[10:15] = True
        observed = np.ones(30, dtype=bool)
        observed[8:17] = False
        self.masks = [(observed, target)]
        self.spec = dict(kernels=2, length=7, sparsity=.1, steps=5, seed=0)

    def test_microbatch_gradient_matches_effective_batch(self):
        cfg = OmegaConf.merge(self.cfg, {'unrolling_steps': 5})
        model = make_model(self.reference, 2, 7, .1, cfg, 'cpu')
        rows, phases = np.arange(7), np.zeros(7, dtype=int)
        large = backward_batch(model, self.data, rows, phases, self.masks, 7, .01)
        gradient = model.H.grad.clone()
        model.zero_grad(set_to_none=True)
        small = backward_batch(model, self.data, rows, phases, self.masks, 2, .01)
        self.assertAlmostEqual(large, small, places=6)
        torch.testing.assert_close(model.H.grad, gradient, rtol=1e-5, atol=1e-7)

    def test_interrupted_refit_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            full, resumed = Path(directory)/'full', Path(directory)/'resumed'
            full.mkdir()
            resumed.mkdir()
            expected, _ = fit_candidate(self.reference, self.spec, self.data, None, None,
                                         self.masks, self.cfg, full, fixed_epochs=4)
            def interrupt(state, path):
                save_checkpoint(state, path)
                if state['epoch'] == 2:
                    raise InterruptedError('Simulated interruption after a saved epoch')
            with patch('src.experiments.responses.dunl_search_fit.save_checkpoint', side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    fit_candidate(self.reference, self.spec, self.data, None, None,
                                   self.masks, self.cfg, resumed, fixed_epochs=4)
            actual, state = fit_candidate(self.reference, self.spec, self.data, None, None,
                                          self.masks, self.cfg, resumed, fixed_epochs=4)
            torch.testing.assert_close(actual.H, expected.H, rtol=0, atol=0)
            self.assertTrue(state['complete'])
            self.assertEqual(state['epoch'], 4)


if __name__ == '__main__':
    unittest.main()
