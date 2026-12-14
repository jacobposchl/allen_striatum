"""Local split-half distributions and held-out checks of temporal response variation."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.spatial.distance import cdist

from src.experiments.reconstruction.pooled_data import CONDITIONS, load_cached
from src.experiments.reconstruction.validation_data import validation_records
from src.experiments.reconstruction.conditional_groups import masked_mean, score_predictions


def match_local_trials(minutes, durations, time_scale, duration_scale):
    """Greedily pair nearby trials in time and bout duration; leave at most one unused."""
    features = np.column_stack([np.asarray(minutes) / time_scale, np.asarray(durations) / duration_scale])
    distances = cdist(features, features)
    np.fill_diagonal(distances, np.inf)
    pairs = []
    for _ in range(len(features) // 2):
        a, b = np.unravel_index(np.argmin(distances), distances.shape)
        pairs.append((a, b))
        distances[[a, b], :] = np.inf
        distances[:, [a, b]] = np.inf
    return np.array(pairs, dtype=int)


def response_frequencies(labels, count):
    return np.stack([(labels == k).mean(0) for k in range(count)], axis=-1)


def distribution_overlap(first, second):
    return 1 - .5 * np.abs(first - second).sum(-1)


def paired_error_comparisons(errors, segments, cfg):
    names = [('Local temporal variation', 'Decoder condition mean', 'Decoder local mean'),
             ('Trial variation beyond local mean', 'Decoder local mean', 'Full trial decoder'),
             ('All trial variation', 'Decoder condition mean', 'Full trial decoder')]
    blocks = np.unique(segments)
    rng = np.random.default_rng(cfg.seed)
    draws = rng.integers(0, len(blocks), (cfg.bootstrap_samples, len(blocks)))
    rows = []
    for description, baseline, model in names:
        sums = np.array([[errors.loc[segments == b, name].sum() for name in [baseline, model]] for b in blocks])
        boot = sums[draws].sum(1)
        gain = 100 * (1 - boot[:, 1] / boot[:, 0])
        low, high = np.quantile(gain, [.025, .975])
        rows.append(dict(comparison=description, baseline=baseline, model=model,
                         improvement_percent=100 * (1 - errors[model].mean() / errors[baseline].mean()),
                         low=low, high=high))
    return pd.DataFrame(rows)


def run(cfg):
    source, reference, output = Path(cfg.source), Path(cfg.reference), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    train_cfg = OmegaConf.create(checkpoint['config'])
    if checkpoint['epoch'] != train_cfg.epochs:
        raise ValueError('Cached predictions must match the best checkpoint')
    record = load_cached(train_cfg, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    if checkpoint['unit_ids'] != units.id.astype(int).tolist() or checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint and data orders differ')
    train = trials.split.eq('train').to_numpy()
    held = trials.split.eq('validation').to_numpy()
    target = record['targets'].numpy()
    predicted = np.empty_like(target)
    mask = np.empty(target.shape, dtype=bool)
    splits = validation_records(record, train_cfg)
    for folder, take, key in [('training', train, 'train'), ('validation', held, 'validation')]:
        predicted[take] = np.load(source / folder / 'cache' / f'{checkpoint["recording"]}_diagnostic_reconstruction.npy')
        mask[take] = splits[key]['diagnostic_mask'].numpy()
    template_table = pd.read_csv(reference / 'response_templates.csv')
    templates = template_table.iloc[:, 1:].to_numpy().T
    times = template_table.iloc[:, 0].to_numpy()
    response_count = len(templates)
    labels = cdist(predicted.reshape(-1, len(times)), templates).argmin(1).reshape(predicted.shape[:2])
    time_bins = np.sort(trials.time_segment.unique())
    condition_ids = np.array([CONDITIONS.index(c) for c in trials.condition])
    cell_ids = trials.time_segment.to_numpy() * len(CONDITIONS) + condition_ids
    n_cells = len(time_bins) * len(CONDITIONS)
    n_units = len(units)
    frequencies = np.full((n_cells, n_units, response_count), np.nan)
    reliability = np.full((n_cells, n_units), np.nan)
    local_pred = np.full((n_cells, n_units, len(times)), np.nan)
    local_raw = np.full_like(local_pred, np.nan)
    local_held = np.full_like(local_pred, np.nan)
    split_prevalence = np.full((cfg.split_repeats, n_cells, 2, response_count), np.nan)
    # Repeat labels remain per neuron × trial; no neuron is required to stay in one family.
    rows, member_rows, pair_rows = [], [], []
    overlap_samples = np.full((cfg.split_repeats, n_cells, n_units), np.nan, dtype=np.float32)
    rng = np.random.default_rng(cfg.seed)
    for cell in range(n_cells):
        segment, condition = divmod(cell, len(CONDITIONS))
        training = np.flatnonzero(train & (cell_ids == cell))
        validation = np.flatnonzero(held & (cell_ids == cell))
        eligible = len(training) >= cfg.minimum_training_trials
        item = dict(cell=cell, time_segment=segment, condition=CONDITIONS[condition],
                    training_trials=len(training), heldout_trials=len(validation), eligible=eligible)
        if not eligible:
            rows.append(item)
            continue
        selected = trials.iloc[training]
        pairs = match_local_trials(selected.onset_s.to_numpy() / 60, selected.bout_duration_s.to_numpy(),
                                   cfg.pair_time_scale_minutes, cfg.pair_duration_scale_seconds)
        paired_rows = training[pairs]
        for a, b in paired_rows:
            pair_rows.append(dict(cell=cell, first_trial=int(trials.iloc[a].stored_trial_index),
                                  second_trial=int(trials.iloc[b].stored_trial_index),
                                  time_gap_minutes=abs(trials.iloc[a].onset_s - trials.iloc[b].onset_s) / 60,
                                  duration_gap_seconds=abs(trials.iloc[a].bout_duration_s - trials.iloc[b].bout_duration_s)))
        frequencies[cell] = response_frequencies(labels[training], response_count)
        local_pred[cell], local_raw[cell] = predicted[training].mean(0), target[training].mean(0)
        if len(validation):
            local_held[cell] = masked_mean(target[validation], mask[validation])
        for repeat in range(cfg.split_repeats):
            side = rng.integers(0, 2, len(pairs))
            a = paired_rows[np.arange(len(pairs)), side]
            b = paired_rows[np.arange(len(pairs)), 1 - side]
            first = response_frequencies(labels[a], response_count)
            second = response_frequencies(labels[b], response_count)
            overlap_samples[repeat, cell] = distribution_overlap(first, second)
            split_prevalence[repeat, cell, 0] = first.mean(0)
            split_prevalence[repeat, cell, 1] = second.mean(0)
        reliability[cell] = overlap_samples[:, cell].mean(0)
        item.update(pairs=len(pairs), unused_training_trials=len(training) - 2 * len(pairs),
                    mean_distribution_overlap=reliability[cell].mean())
        rows.append(item)
        for u, unit in enumerate(units.id):
            entry = dict(cell=cell, time_segment=segment, condition=CONDITIONS[condition], unit_id=int(unit),
                         split_half_overlap=reliability[cell, u],
                         dominant_family=int(frequencies[cell, u].argmax() + 1))
            entry.update({f'fraction_R{k + 1}': frequencies[cell, u, k] for k in range(response_count)})
            member_rows.append(entry)
    cells = pd.DataFrame(rows)
    eligible_cells = cells.loc[cells.eligible, 'cell'].to_numpy()
    evaluation = held & np.isin(cell_ids, eligible_cells)
    indices = np.flatnonzero(evaluation)
    condition_pred = np.stack([predicted[train & (condition_ids == c)].mean(0) for c in range(4)])
    condition_raw = np.stack([target[train & (condition_ids == c)].mean(0) for c in range(4)])
    scores, unit_scores, error_table = score_predictions(target[evaluation], mask[evaluation], {
        'Training mean': target[train].mean(0),
        'Condition mean': condition_raw[condition_ids[evaluation]],
        'Local condition mean': local_raw[cell_ids[evaluation]],
        'Decoder condition mean': condition_pred[condition_ids[evaluation]],
        'Decoder local mean': local_pred[cell_ids[evaluation]],
        'Full trial decoder': predicted[evaluation],
    }, trials.loc[evaluation], units, cfg)
    error_table = error_table.reset_index(drop=True)
    segments = trials.loc[evaluation, 'time_segment'].to_numpy()
    comparisons = paired_error_comparisons(error_table, segments, cfg)
    # Group checks use predictions from masked held-out trials, never their hidden spikes to assign labels.
    family_data, family_summary, family_curves = [], [], []
    validation_curves = {}
    rng = np.random.default_rng(cfg.seed + 1)
    unique_segments = np.unique(segments)
    draws = rng.integers(0, len(unique_segments), (cfg.bootstrap_samples, len(unique_segments)))
    for k in range(response_count):
        selected_mask = mask[evaluation] & (labels[evaluation] == k)[..., None]
        denom = selected_mask.sum(1)
        numerator = (target[evaluation] * selected_mask).sum(1)
        pred_num = (predicted[evaluation] * selected_mask).sum(1)
        denominator = denom.sum(0)
        observed = numerator.sum(0) / denominator
        model_curve = pred_num.sum(0) / denominator
        # Remove the same neuron's local average to check variation beyond local mean responses.
        residual_num = ((target[evaluation] - local_raw[cell_ids[evaluation]]) * selected_mask).sum(1)
        residual_pred = ((predicted[evaluation] - local_pred[cell_ids[evaluation]]) * selected_mask).sum(1)
        block_num = np.stack([numerator[segments == s].sum(0) for s in unique_segments])
        block_den = np.stack([denom[segments == s].sum(0) for s in unique_segments])
        boot = block_num[draws].sum(1) / np.maximum(block_den[draws].sum(1), 1)
        validation_curves[k] = dict(observed=observed, predicted=model_curve,
                                    low=np.quantile(boot, .025, axis=0), high=np.quantile(boot, .975, axis=0),
                                    observed_residual=residual_num.sum(0) / denominator,
                                    predicted_residual=residual_pred.sum(0) / denominator)
        family_summary.append(dict(response_family=k + 1,
            heldout_neuron_trials=int((labels[evaluation] == k).sum()),
            observed_predicted_shape_correlation=np.corrcoef(observed, model_curve)[0, 1],
            residual_shape_correlation=np.corrcoef(validation_curves[k]['observed_residual'],
                                                  validation_curves[k]['predicted_residual'])[0, 1]))
        for b, t in enumerate(times):
            item = dict(response_family=k + 1, time_s=t)
            item.update({name: value[b] for name, value in validation_curves[k].items()})
            family_curves.append(item)
        for cell in eligible_cells:
            use = evaluation & (cell_ids == cell)
            point_mask = mask[use] & (labels[use] == k)[..., None]
            n = point_mask.sum((0, 1))
            for b, t in enumerate(times):
                family_data.append(dict(cell=int(cell), response_family=k + 1, time_s=t,
                    observed=float((target[use, :, b] * point_mask[:, :, b]).sum() / n[b]) if n[b] else np.nan,
                    predicted=float((predicted[use, :, b] * point_mask[:, :, b]).sum() / n[b]) if n[b] else np.nan,
                    hidden_observations=int(n[b])))
    # Select familiar-neuron time contrasts using training predictions and validation availability only.
    examples = []
    for unit in cfg.example_units:
        u = int(np.flatnonzero(units.id.to_numpy() == unit)[0])
        candidates = []
        for c in range(4):
            available = cells[cells.eligible & cells.condition.eq(CONDITIONS[c]) & (cells.heldout_trials >= 2)].cell.to_numpy()
            for a in available:
                for b in available[available > a]:
                    change = np.mean((local_pred[a, u] - local_pred[b, u]) ** 2)
                    candidates.append((change, int(a), int(b)))
        if candidates:
            change, a, b = max(candidates)
            examples.append(dict(unit_id=int(unit), neuron_index=u, early_cell=a, late_cell=b,
                                 condition=cells.iloc[a].condition, predicted_change_rms=np.sqrt(change)))
    # Compare same-condition periods directly: genuine change is not penalized by the local overlap measure.
    change_rows = []
    for c in range(4):
        available = cells[cells.eligible & cells.condition.eq(CONDITIONS[c])].cell.to_numpy()
        for a, b in zip(available[:-1], available[1:]):
            total_variation = .5 * np.abs(frequencies[a] - frequencies[b]).sum(-1)
            for u, unit in enumerate(units.id):
                change_rows.append(dict(unit_id=int(unit), condition=CONDITIONS[c], early_cell=int(a), late_cell=int(b),
                    distribution_change=total_variation[u], early_local_overlap=reliability[a, u], late_local_overlap=reliability[b, u]))
    output.mkdir(parents=True)
    (output / 'cache').mkdir()
    OmegaConf.save(cfg, output / 'config.yaml')
    for name, frame in [('local_cells', cells), ('neuron_local_distributions', pd.DataFrame(member_rows)),
                        ('matched_trial_pairs', pd.DataFrame(pair_rows)), ('heldout_prediction_scores', scores),
                        ('heldout_unit_scores', unit_scores), ('heldout_temporal_comparisons', comparisons),
                        ('local_family_validation_curves', pd.DataFrame(family_data)),
                        ('heldout_family_summary', pd.DataFrame(family_summary)),
                        ('heldout_family_curves', pd.DataFrame(family_curves)),
                        ('neuron_temporal_distribution_changes', pd.DataFrame(change_rows)),
                        ('example_selection', pd.DataFrame(examples))]:
        frame.to_csv(output / f'{name}.csv', index=False)
    errors = trials.loc[evaluation, ['stored_trial_index', 'time_segment', 'condition']].reset_index(drop=True)
    pd.concat([errors, error_table], axis=1).to_csv(output / 'heldout_trial_errors.csv', index=False)
    np.savez_compressed(output / 'cache' / 'local_results.npz', frequencies=frequencies,
        reliability=reliability, split_overlap=overlap_samples, split_prevalence=split_prevalence,
        local_prediction=local_pred, local_observed=local_held, local_training_observed=local_raw)
    from src.experiments.reconstruction.local_response_validation_plots import plot_results, plot_pooled_prevalence, plot_response_sequences
    plot_pooled_prevalence(cfg, output, trials, labels, len(templates))
    plot_response_sequences(cfg, output, trials, units, labels, len(templates))
    plot_results(cfg, output, reference, trials, units, cells, frequencies, reliability, split_prevalence,
                 templates, times, validation_curves, comparisons, examples, local_pred, local_held)
    print(f'Eligible cells: {len(eligible_cells)}/{n_cells}; validation trials: {len(indices)}/{held.sum()}', flush=True)
    print(f'Mean local distribution overlap: {np.nanmean(reliability):.3f}', flush=True)
    print(comparisons.to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
