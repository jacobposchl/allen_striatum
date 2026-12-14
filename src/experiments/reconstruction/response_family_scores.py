"""Direct template R-squared and late-activity diagnostics for fixed latent clusters."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.experiments.reconstruction.response_family_sweep import excluded_family_templates
from src.experiments.reconstruction.response_family_score_plots import make_plots, plot_late_examples


def response_scores(observed, predicted):
    """Score aligned curves without fitting gain, baseline, shift, or time warping."""
    centered = observed - observed.mean(1, keepdims=True)
    target_variance = (centered**2).sum(1)
    prediction_centered = predicted - predicted.mean(1, keepdims=True)
    norms = np.sqrt(target_variance * (prediction_centered**2).sum(1))
    supported = (target_variance > 1e-10) & np.isfinite(predicted).all(1)
    r2 = 1 - np.divide(((observed-predicted)**2).sum(1), target_variance,
                        out=np.full(len(observed), np.nan), where=supported)
    r = np.divide((centered*prediction_centered).sum(1), norms,
                  out=np.full(len(observed), np.nan), where=supported & (norms > 1e-10))
    return dict(r=r, r2=r2)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    assignments = pd.read_csv(output/'assignments.csv')
    directory = source/'recordings/2024-12-10'
    units, trials = pd.read_csv(directory/'units.csv'), pd.read_csv(directory/'trials.csv')
    neuron = np.tile(np.arange(len(units)), len(trials))
    trial = np.repeat(np.arange(len(trials)), len(units))
    np.testing.assert_array_equal(assignments.unit_id, units.id.to_numpy()[neuron])
    np.testing.assert_array_equal(assignments.stored_trial_index, trials.stored_trial_index.to_numpy()[trial])
    with np.load(source/'cache/2024-12-10.npz') as saved:
        counts = saved['counts'].reshape(-1, 35, 5).sum(-1).astype(float)
    observed = gaussian_filter1d(counts, cfg.smoothing_ms/100, axis=1)
    centered = observed - observed.mean(1, keepdims=True)
    scale = centered.std(1)
    valid = scale > 1e-10
    shapes = np.divide(centered, scale[:, None], out=np.zeros_like(centered), where=valid[:, None])
    times = -.45 + .1*np.arange(35)
    peak_time = times[observed.argmax(1)]
    spikes = counts.sum(1)
    late = valid & (peak_time > 1)
    strata = dict(all_nonflat=valid, peak_at_or_before_1s=valid & ~late,
                  peak_after_1s=late, peak_after_1s_over5=late & (spikes > 5))
    pd.DataFrame([dict(group=name, pairs=int(include.sum()), fraction_of_nonflat=include.sum()/valid.sum())
                  for name, include in strata.items()]).to_csv(output/'response_timing_support.csv', index=False)
    summaries, neuron_rows, timing_rows = [], [], []
    rng = np.random.default_rng(cfg.seed)
    for k in [1] + list(cfg.clusters):
        labels = np.zeros(len(shapes), dtype=int) if k == 1 else assignments[f'k{k}'].to_numpy()-1
        for exclusion, grouping in [('leave_trial_out', trial), ('leave_neuron_out', neuron)]:
            references, _, _ = excluded_family_templates(shapes, valid, labels, grouping, k)
            scores = response_scores(shapes, references)
            for stratum, include in strata.items():
                for metric, values in scores.items():
                    keep = include & np.isfinite(values)
                    frame = pd.DataFrame(dict(neuron=neuron[keep], score=values[keep]))
                    grouped = frame.groupby('neuron').score.agg(['mean', 'size'])
                    grouped = grouped[grouped['size'] >= cfg.minimum_neuron_pairs]
                    if grouped.empty:
                        continue
                    draws = rng.integers(len(grouped), size=(cfg.confidence_repeats, len(grouped)))
                    lo, hi = np.quantile(np.median(grouped['mean'].to_numpy()[draws], axis=1), [.025, .975])
                    summaries.append(dict(k=k, exclusion=exclusion, stratum=stratum, metric=metric,
                        median_neuron_score=grouped['mean'].median(), ci_low=lo, ci_high=hi,
                        neurons=len(grouped), scored_pairs=int(grouped['size'].sum()),
                        fraction_pairs_positive=float((values[keep] > 0).mean())))
                    neuron_rows.extend(dict(k=k, exclusion=exclusion, stratum=stratum, metric=metric,
                        unit_id=int(units.iloc[n].id), score=row['mean'], pairs=int(row['size']))
                        for n, row in grouped.iterrows())
            if exclusion == 'leave_neuron_out':
                for family in range(k):
                    chosen = valid & (labels == family)
                    pred_peak = times[references[chosen].argmax(1)]
                    timing_rows.append(dict(k=k, family=family+1, nonflat_pairs=int(chosen.sum()),
                        fraction_observed_peak_after_1s=float(late[chosen].mean()),
                        fraction_template_peak_after_1s=float((pred_peak > 1).mean()),
                        fraction_spikes_after_1s=float(counts[chosen][:,times > 1].sum()/counts[chosen].sum()),
                        mean_r=float(np.nanmean(scores['r'][chosen])), mean_r2=float(np.nanmean(scores['r2'][chosen]))))
                if k == 3:
                    examples = plot_late_examples(output, shapes, references, labels, late & (spikes > 5),
                        assignments, scores, cfg)
                    pd.DataFrame(examples).to_csv(output/'k3_late_examples.csv', index=False)
        print(f'Scored K={k}: full-window correlation and R-squared', flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'response_fit_metrics.csv', index=False)
    pd.DataFrame(neuron_rows).to_csv(output/'response_fit_neuron_metrics.csv', index=False)
    pd.DataFrame(timing_rows).to_csv(output/'family_late_activity.csv', index=False)
    original = pd.read_csv(output/'response_agreement.csv')
    for exclusion in ['leave_trial_out', 'leave_neuron_out']:
        before = original[original.exclusion.eq(exclusion) & original.activity_range.eq('all_nonflat')].sort_values('k')
        after = summary[summary.exclusion.eq(exclusion) & summary.stratum.eq('all_nonflat') & summary.metric.eq('r') & summary.k.gt(1)].sort_values('k')
        np.testing.assert_allclose(before.median_neuron_r, after.median_neuron_score, atol=1e-10)
    make_plots(output, summary, cfg)
    provenance = OmegaConf.load(output/'config.yaml')
    provenance.response_fit_metrics = dict(
        definition='R2 = 1 - sum((observed_shape-family_template)^2) / sum((observed_shape-mean(observed_shape))^2). Pearson r is retained separately, not squared.',
        normalization='100-ms counts, Gaussian sigma100ms temporal smoothing, each nonflat observed curve z-scored over all 35 bins. Family templates average normalized curves; templates are not re-normalized or fitted to queries. These are shape scores, not raw firing-rate R2.',
        exclusion='Template excludes either the whole query trial or the whole query neuron. Original all-point latent assignments are unchanged. This is descriptive template agreement, not held-out model prediction.',
        summary='Mean pair score within neuron, requiring at least ten valid pairs, then median across neurons. 95% intervals bootstrap neurons. Flat observed curves have undefined scores.',
        timing='Late means the first maximum of the smoothed observed curve is after 1s. All scores, including late-response strata, use the entire -0.5 to +3s window. K3 examples are seeded random selections from late-peaking pairs with more than five spikes.')
    OmegaConf.save(provenance, output/'config.yaml')
    print('Original correlation scores reproduced; assignments unchanged.', flush=True)
