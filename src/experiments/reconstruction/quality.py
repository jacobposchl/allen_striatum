"""Per-neuron reconstruction fidelity, separating mean responses and trial variation."""
import numpy as np
import pandas as pd
from scipy.special import gammaln


def safe_ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=np.asarray(denominator) > 1e-12)


def correlation(actual, predicted, axis):
    actual = actual - actual.mean(axis, keepdims=True)
    predicted = predicted - predicted.mean(axis, keepdims=True)
    actual_ss, predicted_ss = (actual ** 2).sum(axis), (predicted ** 2).sum(axis)
    denominator = np.where((actual_ss > 1e-12) & (predicted_ss > 1e-12), np.sqrt(actual_ss * predicted_ss), 0)
    return safe_ratio((actual * predicted).sum(axis), denominator)


def variance_explained(actual, predicted, baseline, axis):
    return 1 - safe_ratio(((actual - predicted) ** 2).sum(axis), ((actual - baseline) ** 2).sum(axis))


def unit_metrics(counts, predictions, bin_size_s, analysis_bin_s=.1):
    factor = round(analysis_bin_s / bin_size_s)
    if factor < 1 or counts.shape[-1] % factor or not np.isclose(factor * bin_size_s, analysis_bin_s):
        raise ValueError('Analysis bins must be exact multiples of original count bins')
    actual = counts.astype(float)
    predicted = predictions.astype(float)
    nll = (predicted - actual * np.log(predicted) + gammaln(actual + 1)).mean((0, 2))
    actual = actual.reshape(*actual.shape[:2], actual.shape[-1] // factor, factor).sum(-1) / analysis_bin_s
    predicted = predicted.reshape(*predicted.shape[:2], predicted.shape[-1] // factor, factor).sum(-1) / analysis_bin_s
    actual_psth, predicted_psth = actual.mean(0), predicted.mean(0)
    actual_rate, predicted_rate = actual.mean(-1), predicted.mean(-1)
    actual_deviation, predicted_deviation = actual - actual_psth, predicted - predicted_psth
    actual_shape = actual_deviation - actual_deviation.mean(-1, keepdims=True)
    predicted_shape = predicted_deviation - predicted_deviation.mean(-1, keepdims=True)
    return pd.DataFrame(dict(
        nll=nll, observed_mean_hz=actual.mean((0, 2)), predicted_mean_hz=predicted.mean((0, 2)),
        psth_split_half_r=correlation(actual[::2].mean(0), actual[1::2].mean(0), -1),
        psth_r=correlation(actual_psth, predicted_psth, -1),
        psth_r2=variance_explained(actual_psth, predicted_psth, actual_psth.mean(-1, keepdims=True), -1),
        trial_rate_r=correlation(actual_rate, predicted_rate, 0),
        trial_rate_r2=variance_explained(actual_rate, predicted_rate, actual_rate.mean(0), 0),
        full_r2_vs_empirical_psth=variance_explained(actual, predicted, actual_psth, (0, 2)),
        trial_deviation_r2=variance_explained(actual_deviation, predicted_deviation, 0, (0, 2)),
        trial_shape_r2=variance_explained(actual_shape, predicted_shape, 0, (0, 2))))


def summarize_units(table):
    rows = []
    for (key, variant), group in table.groupby(['recording_id', 'variant'], sort=False):
        for cohort, selected in [('all', group), ('active_1hz', group.loc[group.observed_mean_hz.ge(1)])]:
            row = dict(recording_id=key, session=key[7:17], variant=variant, cohort=cohort, units=len(selected),
                       mean_nll=selected.nll.mean(),
                       mean_rate_across_units_r=float(correlation(selected.observed_mean_hz.to_numpy(),
                                                                  selected.predicted_mean_hz.to_numpy(), 0)),
                       psth_r2_positive_fraction=selected.psth_r2.gt(0).mean())
            for name in ['psth_r', 'psth_r2', 'trial_rate_r', 'trial_rate_r2', 'full_r2_vs_empirical_psth',
                         'trial_deviation_r2', 'trial_shape_r2']:
                row[name + '_median'] = selected[name].median() if selected[name].notna().any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
