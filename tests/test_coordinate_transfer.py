"""Checks for source-only fitting, neuron grouping, and absolute coordinate metrics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score

from src.experiments.tuning.coordinate_transfer import (
    COORDINATES, fit_readouts, metrics, neuron_average, neuron_splits, predict,
)


def test_source_fit_and_frozen_prediction():
    rng = np.random.default_rng(32)
    units = np.repeat(np.arange(45), 4)
    x = rng.normal(size=(len(units), 12))
    target = rng.normal(size=(45, 3))[units] * 100 + [4100, 4000, 5000]
    frame = pd.DataFrame(target, columns=COORDINATES)
    frame['unit_id'] = units
    frame['window_rate_hz'] = rng.uniform(1, 30, len(units))
    cfg = OmegaConf.create(dict(components=5, inner_folds=3, seed=27, ridge_fractions=[.001, .1, 1]))
    fitted = fit_readouts(frame, x, cfg)
    prediction = predict(fitted, frame, x)
    # Equal trial counts make the weighted fit equivalent to ordinary PLS.
    for index in range(3):
        reference = PLSRegression(n_components=5, scale=True).fit(x, target[:, index])
        np.testing.assert_allclose(prediction[:, 0, index], reference.predict(x).ravel(), atol=1e-7)
        explicit = ((x - fitted['x_mean']) @ fitted['pls_directions'][index]
                    @ fitted['pls_y_loadings'][index] + fitted['y_mean'][index])
        np.testing.assert_allclose(prediction[:, 0, index], explicit, atol=1e-9)
    # Destination labels cannot influence inference; batching cannot recenter it.
    altered = frame.copy()
    altered[COORDINATES] = 1e9
    np.testing.assert_array_equal(predict(fitted, altered, x), prediction)
    split = np.concatenate([predict(fitted, frame.iloc[:51], x[:51]),
                            predict(fitted, frame.iloc[51:], x[51:])])
    np.testing.assert_allclose(split, prediction, atol=1e-10)
    seen = np.zeros(len(frame), int)
    for train, test in neuron_splits(frame, 5, 27):
        assert not set(units[train]) & set(units[test])
        seen[test] += 1
    assert (seen == 1).all()


def test_neuron_aggregation_and_absolute_metrics():
    values = np.array([[1., 2.], [6., 4.], [3., 4.]])
    np.testing.assert_array_equal(neuron_average(values, np.array([7, 2, 7])), [[6., 4.], [2., 3.]])
    y = np.arange(10.) * 10 + 4000
    shifted = y + 200
    result = metrics(y, shifted)
    assert result['r2'] == r2_score(y, shifted)
    assert result['r2'] < 0 and np.isclose(result['correlation'], 1)
    assert result['mae_um'] == 200 and result['bias_um'] == 200
    assert np.isnan(metrics(y, np.full(len(y), 4000.))['correlation'])


if __name__ == '__main__':
    test_source_fit_and_frozen_prediction()
    test_neuron_aggregation_and_absolute_metrics()
    print('Coordinate-transfer tests passed.')
