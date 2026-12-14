"""Check fixed session-stratified folds and repeated held-out identity scoring."""
import unittest

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.embeddings.identity_decoding_epochs import evaluate, neuron_splits


def test_fixed_folds_and_heldout_scores():
    sessions = np.repeat(['s0', 's1', 's2', 's3'], 12)
    frame = pd.DataFrame({'recording_id': sessions, 'animal': np.repeat(['a', 'b'], 24)})
    cfg = OmegaConf.create({'C': 1., 'max_iter': 1000, 'seeds': [0, 1, 2]})
    splits = neuron_splits(frame, list(cfg.seeds), 4)
    again = neuron_splits(frame, list(cfg.seeds), 4)
    for folds, repeated in zip(splits, again):
        for (train, test), (same_train, same_test) in zip(folds, repeated):
            np.testing.assert_array_equal(train, same_train)
            np.testing.assert_array_equal(test, same_test)
            assert not set(train) & set(test)
            assert frame.iloc[train].recording_id.nunique() == 4
            assert frame.iloc[test].recording_id.nunique() == 4
    values = np.eye(4)[np.repeat(np.arange(4), 12)]
    metrics, recalls, predictions = evaluate(values, frame, splits, cfg, epoch=5)
    assert predictions.shape == (6, 48)
    assert all(row['balanced_accuracy'] == 1 for row in metrics)
    assert all(row['chance'] == (.5 if row['target'] == 'animal' else .25) for row in metrics)
    assert len(recalls) == 18


def test_smallest_session_limits_folds():
    frame = pd.DataFrame({'recording_id': ['a']*4+['b']*8})
    with unittest.TestCase().assertRaisesRegex(ValueError, 'at least n_splits'):
        neuron_splits(frame, [0], 5)


if __name__ == '__main__':
    test_fixed_folds_and_heldout_scores()
    test_smallest_session_limits_folds()
    print('Passed identity probe fold matching, holdout coverage, and scoring checks.')
