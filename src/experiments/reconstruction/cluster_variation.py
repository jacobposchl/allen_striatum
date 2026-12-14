"""Separate loss of mean response from loss of trial-varying response structure."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.experiments.reconstruction.cluster_prediction import prepare


def variation_components(reference, compressed, groups=None, shape_only=False):
    """Descriptive decomposition on matched trials, not a fitted predictor.

    Each method is centered on its own neuron-by-bin mean within the specified
    trial groups. Temporal demeaning additionally removes each trial's mean rate.
    """
    reference, compressed = np.asarray(reference, float).copy(), np.asarray(compressed, float).copy()
    if reference.shape != compressed.shape or reference.ndim != 3:
        raise ValueError('Expected matching trial × neuron × time arrays')
    if shape_only:
        reference -= reference.mean(-1, keepdims=True)
        compressed -= compressed.mean(-1, keepdims=True)
    original_error = ((reference - compressed) ** 2).mean((0, 2))
    if groups is None:
        groups = np.zeros(len(reference))
    for group in np.unique(groups):
        rows = groups == group
        reference[rows] -= reference[rows].mean(0, keepdims=True)
        compressed[rows] -= compressed[rows].mean(0, keepdims=True)
    reference_variance = (reference ** 2).mean((0, 2))
    template_variance = (compressed ** 2).mean((0, 2))
    mismatch = ((reference - compressed) ** 2).mean((0, 2))
    covariance = (reference * compressed).mean((0, 2))
    retained = np.full_like(mismatch, np.nan)
    np.divide(mismatch, reference_variance, out=retained, where=reference_variance > 1e-10)
    return dict(reference_variance=reference_variance, template_variance=template_variance,
                centered_mismatch=mismatch, retained_variation=1 - retained,
                covariance=covariance, mean_curve_error=original_error - mismatch,
                total_error=original_error)


def run(cfg):
    from src.experiments.reconstruction.cluster_variation_plots import population_plot, unit_figures, gallery

    output, source = Path(cfg.output), Path(cfg.prediction_source)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    with threadpool_limits(limits=cfg.cpu_threads):
        data = prepare(cfg)
        held, units = data['held'], data['units']
        trials = data['trials'].iloc[held].reset_index(drop=True)
        full = data['reconstructed'][held]
        assignments = pd.read_csv(source / 'assignments.csv')
        selected = assignments[assignments.split.eq('validation')]
        np.testing.assert_array_equal(selected.unit_id.to_numpy(), np.tile(units.id, len(held)))
        np.testing.assert_array_equal(selected.stored_trial_index.to_numpy(), np.repeat(trials.stored_trial_index, len(units)))
        templates_frame = pd.read_csv(source / 'response_templates.csv')
        scores = pd.read_csv(source / 'neuron_scores.csv')
        summary, unit_rows = [], []
        methods = [('across_trials', None, False), ('within_condition', trials.condition.to_numpy(), False),
                   ('shape_only', None, True)]
        example = None
        for k in cfg.clusters:
            table = templates_frame[templates_frame.k.eq(k)]
            templates = table.pivot(index='cluster', columns='time_s', values='template').sort_index().to_numpy()
            labels = selected[f'k{k}'].to_numpy().reshape(len(held), len(units)) - 1
            compressed = templates[labels]
            occupied = [len(np.unique(labels[:, n])) for n in range(len(units))]
            modal = [np.bincount(labels[:, n], minlength=k).max() / len(labels) for n in range(len(units))]
            for name, groups, shape_only in methods:
                components = variation_components(full, compressed, groups, shape_only)
                denominator = components['reference_variance'].sum()
                summary.append(dict(k=k, comparison=name,
                    retained_variation=1 - components['centered_mismatch'].sum() / denominator,
                    template_variance_ratio=components['template_variance'].sum() / denominator,
                    reference_variance=components['reference_variance'].mean(),
                    template_variance=components['template_variance'].mean(),
                    centered_mismatch=components['centered_mismatch'].mean(),
                    mean_curve_error=components['mean_curve_error'].mean(),
                    total_error=components['total_error'].mean(),
                    median_neuron_retention=np.nanmedian(components['retained_variation'])))
                for neuron, unit_id in enumerate(units.id):
                    row = dict(k=k, comparison=name, unit_id=unit_id, occupied_templates=occupied[neuron],
                               modal_template_fraction=modal[neuron])
                    row.update({key: value[neuron] for key, value in components.items()})
                    unit_rows.append(row)
                if name == 'across_trials':
                    previous = pd.read_csv(source / 'summary.csv').set_index('method').loc[f'k{k}']
                    np.testing.assert_allclose(components['total_error'].mean(), previous.compression_mse, rtol=1e-6)
            if k == cfg.example_k:
                example = compressed
        if example is None:
            raise ValueError('Example K must belong to evaluated cluster counts')
        summary = pd.DataFrame(summary)
        unit_metrics = pd.DataFrame(unit_rows)
        summary.to_csv(output / 'variation_summary.csv', index=False)
        unit_metrics.to_csv(output / 'neuron_variation.csv', index=False)
        print(summary[['k', 'comparison', 'retained_variation', 'template_variance_ratio',
                       'mean_curve_error', 'centered_mismatch']].to_string(index=False), flush=True)
        summary_scores = pd.read_csv(source / 'summary.csv').set_index('method')
        baseline = summary_scores.loc['training_neuron_mean', 'mse']
        continuous = summary_scores.loc['continuous_model', 'mse']
        discrete = summary_scores.loc[f'k{cfg.example_k}', 'mse']
        retained_benefit = (baseline - discrete) / (baseline - continuous)
        pd.DataFrame([dict(neuron_mean_mse=baseline, full_model_mse=continuous, template_mse=discrete,
            fraction_prediction_improvement_retained=retained_benefit,
            relative_mse_increase_vs_full=discrete / continuous - 1)]).to_csv(output / 'prediction_loss.csv', index=False)

        metrics = unit_metrics[unit_metrics.k.eq(cfg.example_k) & unit_metrics.comparison.eq('across_trials')]
        chosen = [dict(unit_id=unit, selection='Previously discussed neuron') for unit in cfg.example_units]
        # Representative retention levels among units with appreciable model variation;
        # selection is descriptive and explicit, not evidence for population prevalence.
        pool = metrics[metrics.reference_variance.ge(metrics.reference_variance.median())]
        used = {row['unit_id'] for row in chosen}
        for quantile in cfg.representative_quantiles:
            target = pool.retained_variation.quantile(quantile)
            available = pool[~pool.unit_id.isin(used)]
            row = available.loc[(available.retained_variation - target).abs().idxmin()]
            chosen.append(dict(unit_id=int(row.unit_id), selection=f'Near retention quantile {quantile:.0%}; upper-half model variance'))
            used.add(int(row.unit_id))
        chosen = pd.DataFrame(chosen)
        missing = set(chosen.unit_id) - set(units.id)
        if missing:
            raise ValueError(f'Requested neurons not included: {missing}')
        chosen = chosen.merge(metrics[['unit_id', 'retained_variation', 'reference_variance', 'occupied_templates', 'modal_template_fraction']], on='unit_id')
        chosen.to_csv(output / 'example_selection.csv', index=False)
        population_plot(summary, unit_metrics, scores, cfg)
        examples = []
        for row in chosen.itertuples():
            neuron = np.flatnonzero(units.id.eq(row.unit_id))[0]
            unit_figures(data, full, example, trials, neuron, metrics, scores, cfg)
            print(f'Plotted unit {row.unit_id}: retention {row.retained_variation:.1%} ({row.selection})', flush=True)
            for condition in trials.condition.unique():
                rows = np.flatnonzero(trials.condition.eq(condition))
                for index in np.unique(np.linspace(0, len(rows)-1, 3).round().astype(int)):
                    trial = trials.iloc[rows[index]]
                    examples.append(dict(unit_id=row.unit_id, condition=condition,
                        stored_trial_index=trial.stored_trial_index, recording_minute=trial.onset_s/60))
        pd.DataFrame(examples).to_csv(output / 'curve_example_trials.csv', index=False)
        gallery(summary, chosen, retained_benefit, cfg)
        print(f'Prediction improvement retained: {retained_benefit:.2%}. Gallery: {output / "index.html"}', flush=True)
