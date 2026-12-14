"""Frozen-template transfer checked on hidden raw spike bins, with source controls."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.experiments.reconstruction.validation_data import distributed_split, training_normalization


def nearest_templates(responses, templates, visible=None):
    flat = responses.reshape(-1, responses.shape[-1])
    weights = np.ones_like(flat) if visible is None else visible.reshape(flat.shape).astype(np.float32)
    exposure = weights.sum(1)
    if np.any(exposure == 0):
        raise ValueError('Template matching needs visible response bins.')
    squared = ((flat ** 2 * weights).sum(1)[:, None] + weights @ (templates ** 2).T -
               2 * (flat * weights) @ templates.T) / exposure[:, None]
    squared = np.maximum(squared, 0)
    order = np.argsort(squared, axis=1)
    first = squared[np.arange(len(flat)), order[:, 0]]
    second = squared[np.arange(len(flat)), order[:, 1]]
    margin = (second - first) / np.maximum(second, 1e-12)
    shape = responses.shape[:-1]
    return order[:, 0].reshape(shape), np.sqrt(first).reshape(shape), margin.reshape(shape)


def load_record(cfg, session, target):
    source = Path(cfg.data_run if target else cfg.reference)
    directory = source / 'recordings' / session
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    data_cfg = OmegaConf.load(Path(cfg.reference) / 'config.yaml').data
    with np.load(source / 'cache' / f'{session}.npz') as cache:
        counts = cache['counts'].astype(np.float32)
        if not target:
            baseline, scale = cache['baseline_hz'], cache['scale_hz']
    if target:
        labels, segments = distributed_split(trials, cfg.split, data_cfg)
        trials['split'] = pd.Series(labels).replace({'validation': 'test'})
        trials['time_segment'] = segments
        inventory = pd.read_csv(Path(cfg.data_run) / 'recordings.csv').set_index('session')
        baseline_counts = np.empty(counts.shape[:2], np.float32)
        with Recording(inventory.loc[session, 'source_path']) as recording:
            if recording.identity != inventory.loc[session, 'source_identity']:
                raise ValueError('Cached spikes and raw recording provenance disagree.')
            edges = trials.onset_s.to_numpy()[:, None] + [data_cfg.baseline_start_s, data_cfg.baseline_stop_s]
            origin = float(recording.info['origin_s'])
            for index, unit in enumerate(units.itertuples()):
                spikes = recording.spikes(int(unit.source_unit_row)) - origin
                baseline_counts[:, index] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=1).ravel()
        baseline, scale, responses = training_normalization(counts, baseline_counts, trials.split.eq('train'), data_cfg)
    else:
        factor = round(data_cfg.response_bin_s / data_cfg.bin_size_s)
        rates = counts.reshape(*counts.shape[:2], -1, factor).sum(-1) / data_cfg.response_bin_s
        responses = (rates - baseline[..., None]) / scale[None, :, None]
        trials['split'] = trials.split.replace({'validation': 'test'})
    if not np.isfinite(responses).all() or responses.shape[:2] != (len(trials), len(units)):
        raise ValueError('Invalid response data.')
    return dict(session=session, trials=trials, units=units, responses=responses,
                baseline=baseline, scale=scale)


def evaluate(record, templates, cutoffs, cfg, output):
    directory = output / record['session']
    directory.mkdir(parents=True, exist_ok=True)
    trials, units, responses = record['trials'], record['units'], record['responses']
    train = trials.split.eq('train').to_numpy()
    test = trials.split.eq('test').to_numpy()
    y = responses[test]
    held_trials = trials.loc[test].reset_index(drop=True)
    unit_mean = responses[train].mean(0)
    static_labels = nearest_templates(unit_mean, templates)[0]
    full_labels, distances, margins = nearest_templates(responses, templates)
    qualified = (distances <= cutoffs[full_labels]) & (margins >= cfg.ambiguity_margin)
    diagnostics = pd.DataFrame(dict(trial_id=np.repeat(trials.stored_trial_index, len(units)),
        unit_id=np.tile(units.id, len(trials)), split=np.repeat(trials.split, len(units)),
        family=(full_labels + 1).ravel(), distance_rmse=distances.ravel(), margin=margins.ravel(),
        within_source_distance=(distances <= cutoffs[full_labels]).ravel(), clear_match=qualified.ravel()))
    diagnostics.to_csv(directory / 'assignments.csv', index=False)
    trials.to_csv(directory / 'trials.csv', index=False)
    units.assign(training_scale_hz=record['scale']).to_csv(directory / 'units.csv', index=False)
    modes = ['zero_change', 'training_neuron_mean', 'fixed_neuron_template', 'matched_template', 'shuffled_templates']
    losses = {mode: np.zeros(len(y)) for mode in modes}
    segments = held_trials.time_segment.to_numpy()
    observed_sums = np.zeros((10, 6, y.shape[-1]))
    observed_counts = np.zeros_like(observed_sums)
    assignments = []
    rng = np.random.default_rng(cfg.seed)
    permutations = [rng.permutation(y.shape[-1]) for _ in range(cfg.temporal_nulls)]
    for repeat in range(cfg.mask_repeats):
        groups = int(np.ceil(y.shape[-1] / cfg.mask_block_bins))
        hidden = np.repeat(rng.random((*y.shape[:2], groups)) < cfg.hidden_fraction,
                           cfg.mask_block_bins, axis=-1)[..., :y.shape[-1]]
        flat_hidden = hidden.reshape(-1, y.shape[-1])
        flat_hidden[~flat_hidden.any(1), 0] = True
        flat_hidden[flat_hidden.all(1), -1] = False
        visible = ~hidden
        labels = nearest_templates(y, templates, visible)[0]
        assignments.append(labels)
        predictors = dict(zero_change=np.zeros_like(y), training_neuron_mean=unit_mean[None],
                          fixed_neuron_template=templates[static_labels][None], matched_template=templates[labels])
        for name, prediction in predictors.items():
            error = (((y - prediction) ** 2 * hidden).sum(-1) / hidden.sum(-1)).mean(1)
            losses[name] += error / cfg.mask_repeats
        for permutation in permutations:
            shuffled = templates[:, permutation]
            null_labels = nearest_templates(y, shuffled, visible)[0]
            error = (((y - shuffled[null_labels]) ** 2 * hidden).sum(-1) / hidden.sum(-1)).mean(1)
            losses['shuffled_templates'] += error / (cfg.mask_repeats * cfg.temporal_nulls)
        for segment in np.unique(segments):
            rows = segments == segment
            for family in range(6):
                selected = hidden[rows] & (labels[rows, :, None] == family)
                observed_sums[segment, family] += (y[rows] * selected).sum(axis=(0, 1))
                observed_counts[segment, family] += selected.sum(axis=(0, 1))
    assignments = np.asarray(assignments)
    agreement = np.max(np.stack([(assignments == k).mean(0) for k in range(6)]), axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        curves = observed_sums.sum(0) / observed_counts.sum(0)
    curve_draws, improvements = [], {name: [] for name in modes if name != 'matched_template'}
    for _ in range(cfg.bootstrap_repeats):
        weights = np.bincount(rng.integers(0, 10, 10), minlength=10)
        sums = (observed_sums * weights[:, None, None]).sum(0)
        denominators = (observed_counts * weights[:, None, None]).sum(0)
        curve_draws.append(np.divide(sums, denominators, out=np.full_like(sums, np.nan), where=denominators > 0))
        trial_weights = weights[segments]
        for name in improvements:
            improvements[name].append(100 * (1 - np.average(losses['matched_template'], weights=trial_weights) /
                                                np.average(losses[name], weights=trial_weights)))
    curve_draws = np.asarray(curve_draws)
    summary = []
    for name in improvements:
        summary.append(dict(session=record['session'], baseline=name,
            matched_mse=losses['matched_template'].mean(), baseline_mse=losses[name].mean(),
            improvement_percent=100 * (1 - losses['matched_template'].mean() / losses[name].mean()),
            low=np.percentile(improvements[name], 2.5), high=np.percentile(improvements[name], 97.5)))
    family_rows = []
    for k in range(6):
        selected = full_labels[test] == k
        corr = np.corrcoef(templates[k], curves[k])[0, 1]
        family_rows.append(dict(session=record['session'], family=f'R{k + 1}',
            test_assignment_fraction=float(selected.mean()), hidden_curve_correlation=corr,
            distance_median=float(np.median(distances[test][selected])) if selected.any() else np.nan,
            source_distance_cutoff=cutoffs[k],
            clear_match_fraction=float(qualified[test][selected].mean()) if selected.any() else np.nan))
    metrics = dict(session=record['session'], neurons=len(units), training_trials=int(train.sum()),
                   test_trials=int(test.sum()), purged_trials=int(trials.split.eq('purged').sum()),
                   within_source_distance=float((distances[test] <= cutoffs[full_labels[test]]).mean()),
                   clear_match_fraction=float(qualified[test].mean()),
                   median_mask_agreement=float(np.median(agreement)),
                   mean_mask_agreement=float(agreement.mean()))
    curve_table = []
    for k in range(6):
        low, high = np.nanquantile(curve_draws[:, k], [.025, .975], axis=0)
        for b in range(y.shape[-1]):
            curve_table.append(dict(family=f'R{k + 1}', bin=b, observed=curves[k, b], low=low[b], high=high[b],
                                    hidden_observations=observed_counts[:, k, b].sum()))
    pd.DataFrame(curve_table).to_csv(directory / 'hidden_response_curves.csv', index=False)
    loss_table = held_trials[['stored_trial_index', 'time_segment', 'condition']].copy()
    for name, values in losses.items():
        loss_table[name] = values
    loss_table.to_csv(directory / 'hidden_bin_errors.csv', index=False)
    (directory / 'cache').mkdir(exist_ok=True)
    np.savez_compressed(directory / 'cache' / 'normalization.npz', baseline_hz=record['baseline'], scale_hz=record['scale'])
    print(f"{record['session']}: {metrics}", flush=True)
    return pd.DataFrame(summary), pd.DataFrame(family_rows), metrics


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(Path(cfg.reference) / 'conditional_response_groups/response_templates.csv')
    templates = table.iloc[:, 1:].to_numpy(dtype=np.float32).T
    times = table.iloc[:, 0].to_numpy()
    if templates.shape != (6, 35) or not np.allclose(np.diff(times), .1):
        raise ValueError('Expected six 100-ms response templates.')
    source = load_record(cfg, '2024-12-10', False)
    train = source['trials'].split.eq('train').to_numpy()
    labels, distances, _ = nearest_templates(source['responses'][train], templates)
    cutoffs = np.array([np.quantile(distances[labels == k], cfg.distance_quantile) for k in range(6)])
    pd.DataFrame(dict(family=[f'R{k + 1}' for k in range(6)], rmse_cutoff=cutoffs)).to_csv(output / 'source_distance_cutoffs.csv', index=False)
    summaries, family_stats, metrics = [], [], []
    for record in [source, load_record(cfg, cfg.target_session, True)]:
        print(f"Matching frozen templates: {record['session']}", flush=True)
        scores, families, info = evaluate(record, templates, cutoffs, cfg, output)
        summaries.append(scores)
        family_stats.append(families)
        metrics.append(info)
    summary, families, metrics = pd.concat(summaries), pd.concat(family_stats), pd.DataFrame(metrics)
    summary.to_csv(output / 'prediction_scores.csv', index=False)
    families.to_csv(output / 'family_fit_summary.csv', index=False)
    metrics.to_csv(output / 'matching_quality.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.reconstruction.response_template_transfer_plots import plot
    plot(cfg, templates, times, summary, families, metrics)
    print(summary.to_string(index=False), flush=True)
    print(families.to_string(index=False), flush=True)
    print(f'Completed: {output}', flush=True)
