"""Verify paired neuron-level folds and readout eligibility on synthetic data."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.experiments.tuning.anchor_weighting_readouts import evaluate_readouts


def test_paired_readouts():
    rng = np.random.default_rng(17)
    y = np.tile([0, 1], 60)
    x = rng.normal(size=(120, 4))
    x[:, 0] = 4 * y + rng.normal(0, .2, 120)
    units = pd.DataFrame(dict(recording='synthetic', id=np.arange(120),
        label=np.where(y, 'D2', 'D1'), ccf_acronym=np.where(y, 'ACB', 'CP'),
        rate_group=np.repeat(['low', 'medium', 'high'], 40), firing_rate_hz=rng.uniform(0, 10, 120)))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        scores = evaluate_readouts(units, {'baseline': x, 'weighted': x.copy()}, path)
        predictions = pd.read_csv(path / 'readout_predictions.csv')
        assert not predictions.duplicated(['recording', 'task', 'method', 'unit_id']).any()
        assert (scores.query("method != 'rate_only'").auc > .99).all()
        for task in ['cell_type', 'region']:
            old = predictions.query("task == @task and method == 'baseline'").sort_values('unit_id')
            new = predictions.query("task == @task and method == 'weighted'").sort_values('unit_id')
            np.testing.assert_array_equal(old.fold, new.fold)
            np.testing.assert_allclose(old.probability, new.probability)
            assert old.fold.nunique() == 5
        assert pd.read_csv(path / 'readout_eligibility.csv').eligible.all()


if __name__ == '__main__':
    test_paired_readouts()
    print('Paired neuron-fold and readout checks passed.')
