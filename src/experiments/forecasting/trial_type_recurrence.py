"""Trial-type recurrence and complementary-neuron prediction at matched cue times."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.trial_recurrence_data import prepare

LABELS = ['Left rewarded', 'Left unrewarded', 'Right rewarded', 'Right unrewarded']


def trajectory_distances(values):
    values = np.asarray(values, float)
    values /= np.linalg.norm(values, axis=-1, keepdims=True)
    flat = values.reshape(len(values), -1)
    centered = values - values.mean(axis=1, keepdims=True)
    return (pairwise_distances(flat, metric='sqeuclidean') / (2 * values.shape[1]),
            pairwise_distances(centered.reshape(len(values), -1), metric='sqeuclidean') / (2 * values.shape[1]))


def nearest(distance, eligible, k):
    if np.any(eligible.sum(1) < k):
        raise ValueError('Insufficient eligible reference trials')
    return np.argsort(np.where(eligible, distance, np.inf), axis=1, kind='stable')[:, :k]


def label_agreement(labels, eligible, neighbors):
    observed = (labels[neighbors] == labels[:, None]).mean(1)
    indicator = np.eye(int(labels.max()) + 1)[labels]
    chance = (eligible @ indicator)[np.arange(len(labels)), labels] / eligible.sum(1)
    return observed, chance


def ratio_interval(numerator, denominator, groups, cfg, *, gain=False):
    unique = np.unique(groups)
    sums = np.array([[numerator[groups == g].sum(), denominator[groups == g].sum()] for g in unique])
    weights = np.random.default_rng(cfg.seed).multinomial(len(unique), np.ones(len(unique))/len(unique), cfg.bootstrap_repeats)
    totals = weights @ sums
    values = totals[:, 0] / totals[:, 1]
    return np.quantile(1 - values if gain else values, [.025, .975])


def label_analysis(table, features, cfg, output):
    full, shape = trajectory_distances(features['full'])
    _, random_shape = trajectory_distances(features['untrained'])
    time = table.goCue_start_time.to_numpy()
    distances = dict(state_and_trajectory=full, trajectory_only=shape, untrained_trajectory=random_shape,
                     time_only=abs(time[:, None] - time[None, :]))
    scores, class_rows, edges, null_rows = [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    for scope, selected in [('minutes_50_60', np.flatnonzero((time >= 3000) & (time + 3 <= 3600))),
                            ('full_session', np.arange(len(table)))]:
        subset = table.iloc[selected]
        times = time[selected]
        gap = abs(times[:, None] - times[None, :])
        eligible = (gap >= cfg.minimum_trial_gap_s) & (gap <= cfg.maximum_trial_gap_s)
        labels_all = subset[['choice', 'reward', 'choice_reward']].to_numpy(int)
        block = ((times - times.min()) // cfg.label_shift_block_s).astype(int)
        # Within-local-block rotations preserve class prevalence and runs in retained trial order.
        permutations = []
        for _ in range(cfg.label_shift_repeats):
            ids = np.arange(len(subset))
            for b in np.unique(block):
                rows = np.flatnonzero(block == b)
                ids[rows] = np.roll(rows, rng.integers(len(rows)))
            permutations.append(ids)
        groups = ((times - times.min()) // 120).astype(int)
        for name, distance in distances.items():
            neighbors = nearest(distance[np.ix_(selected, selected)], eligible, cfg.neighbors)
            edges.append(pd.DataFrame(dict(scope=scope, representation=name,
                          query_trial=np.repeat(subset.stored_trial_index.to_numpy(), cfg.neighbors),
                          neighbor_trial=subset.stored_trial_index.to_numpy()[neighbors].ravel(),
                          rank=np.tile(np.arange(1, cfg.neighbors + 1), len(subset)))))
            for j, target in enumerate(['choice', 'reward', 'choice_reward']):
                labels = labels_all[:, j]
                observed, chance = label_agreement(labels, eligible, neighbors)
                ratio = observed.mean() / chance.mean()
                interval = ratio_interval(observed, chance, groups, cfg)
                null = []
                for repeat, permutation in enumerate(permutations):
                    a, b = label_agreement(labels[permutation], eligible, neighbors)
                    value = a.mean() / b.mean()
                    null.append(value)
                    null_rows.append(dict(scope=scope, representation=name, target=target, repeat=repeat, enrichment=value))
                scores.append(dict(scope=scope, representation=name, target=target, trials=len(subset),
                                   observed_agreement=observed.mean(), chance_agreement=chance.mean(), enrichment=ratio,
                                   ci_low=interval[0], ci_high=interval[1],
                                   shift_tail=(1 + np.sum(np.asarray(null) >= ratio - 1e-12))/(len(null)+1)))
                if target == 'choice_reward':
                    for label, label_name in enumerate(LABELS):
                        group = labels == label
                        class_rows.append(dict(scope=scope, representation=name, label=label_name, trials=int(group.sum()),
                                               observed=observed[group].mean(), chance=chance[group].mean(),
                                               enrichment=observed[group].mean()/chance[group].mean()))
            print(f'Trial types: {scope}, {name}', flush=True)
    scores = pd.DataFrame(scores)
    order = np.argsort(scores.shift_tail.to_numpy())
    q = np.minimum.accumulate((scores.shift_tail.to_numpy()[order] * len(scores) / np.arange(1, len(scores)+1))[::-1])[::-1].clip(0, 1)
    scores.loc[scores.index[order], 'shift_q_bh'] = q
    scores.to_csv(output / 'label_enrichment.csv', index=False)
    pd.DataFrame(class_rows).to_csv(output / 'four_type_enrichment.csv', index=False)
    pd.concat(edges, ignore_index=True).to_csv(output / 'neighbors.csv', index=False)
    pd.DataFrame(null_rows).to_csv(output / 'label_shift_reference.csv', index=False)
    return scores, pd.DataFrame(class_rows), full, shape


def neuron_analysis(table, units, features, counts, context_counts, speed, cfg, output):
    # Sqrt quarter-second counts reduce domination by high-rate cells. Center each trial/unit
    # to ask about response shape rather than mean firing level; this is a reconstruction target.
    targets = np.sqrt(counts.astype(float))
    targets -= targets.mean(axis=-1, keepdims=True)
    times = table.goCue_start_time.to_numpy()
    gap = abs(times[:, None] - times[None, :])
    base_eligible = ((gap >= cfg.minimum_trial_gap_s) & (gap <= cfg.maximum_trial_gap_s)
                     & table.analysis_partition.eq('train').to_numpy()[None, :])
    models = ['latent_state', 'latent_trajectory', 'rate_and_speed', 'known_trial_type']
    summaries, unit_scores, comparison_rows = [], [], []
    example_predictions = {}
    for split in ['probe', 'test']:
        query = np.flatnonzero(table.analysis_partition.eq(split))
        eligible = base_eligible[query]
        baseline_weights = eligible / eligible.sum(1, keepdims=True)
        baseline = (baseline_weights @ targets.reshape(len(table), -1)).reshape(len(query), len(units), -1)
        baseline_error = np.mean((targets[query] - baseline) ** 2, axis=-1)
        model_errors = {name: np.full_like(baseline_error, np.nan) for name in models}
        rate_predictions = np.full((len(query), len(units), 16), np.nan)
        for half in [0, 1]:
            inputs = np.flatnonzero(units.neuron_half.eq(half))
            heldout = np.flatnonzero(units.neuron_half.ne(half))
            raw_distance, shape_distance = trajectory_distances(features[f'half_{half}'])
            control_values = np.column_stack([context_counts[:, inputs].mean(1), speed])
            reference_values = np.sort(control_values[table.analysis_partition.eq('train')], axis=0)
            # Empirical ranks are fitted on training trials only, including tied zeros.
            control = np.column_stack([
                (np.searchsorted(reference_values[:, j], control_values[:, j], side='left')
                 + np.searchsorted(reference_values[:, j], control_values[:, j], side='right'))
                / (2 * len(reference_values)) for j in range(control_values.shape[1])])
            control_distance = pairwise_distances(control)
            for name, distance in [('latent_state', raw_distance), ('latent_trajectory', shape_distance),
                                    ('rate_and_speed', control_distance)]:
                neighbors = nearest(distance[query], eligible, cfg.neighbors)
                prediction = targets[neighbors][:, :, heldout].mean(axis=1)
                model_errors[name][:, heldout] = np.mean((targets[query][:, heldout] - prediction) ** 2, axis=-1)
                if name == 'latent_trajectory':
                    rate_predictions[:, heldout] = counts[neighbors][:, :, heldout].mean(axis=1) / .25
        same_type = eligible & (table.choice_reward.to_numpy()[query, None] == table.choice_reward.to_numpy()[None, :])
        no_same_type = same_type.sum(1) == 0
        same_type[no_same_type] = eligible[no_same_type]
        weights = same_type / same_type.sum(1, keepdims=True)
        prediction = (weights @ targets.reshape(len(table), -1)).reshape(len(query), len(units), -1)
        model_errors['known_trial_type'] = np.mean((targets[query] - prediction) ** 2, axis=-1)
        groups = table.analysis_block.to_numpy(int)[query]
        for name, errors in model_errors.items():
            gain = 1 - errors.sum() / baseline_error.sum()
            ci = ratio_interval(errors.sum(1), baseline_error.sum(1), groups, cfg, gain=True)
            summaries.append(dict(split=split, model=name, trials=len(query), units=len(units),
                                  mse_gain=gain, ci_low=ci[0], ci_high=ci[1],
                                  trial_type_fallback_queries=int(no_same_type.sum())))
            per_unit = np.divide(baseline_error.sum(0)-errors.sum(0), baseline_error.sum(0),
                                 out=np.full(len(units), np.nan), where=baseline_error.sum(0)>0)
            for unit_index, value in enumerate(per_unit):
                unit_scores.append(dict(split=split, model=name, unit_index=unit_index, mse_gain=value))
        # Paired uncertainty: does latent trajectory improve on matching rate/speed or known type?
        for control_name in ['rate_and_speed', 'known_trial_type']:
            difference = model_errors[control_name].sum(1) - model_errors['latent_trajectory'].sum(1)
            interval = ratio_interval(difference, baseline_error.sum(1), groups, cfg)
            comparison_rows.append(dict(split=split, control=control_name,
                                        difference_in_gain=difference.sum()/baseline_error.sum(),
                                        ci_low=interval[0], ci_high=interval[1]))
        example_predictions[split] = dict(query=query, predicted_rates=rate_predictions,
                                          baseline_errors=baseline_error, **model_errors)
        print(f'Complementary-neuron prediction: {split}, {len(query)} queries', flush=True)
    scores = pd.DataFrame(unit_scores).merge(units.reset_index(names='unit_index'), on='unit_index', validate='many_to_one')
    scores.to_csv(output / 'neuron_scores.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'heldout_neuron_summary.csv', index=False)
    pd.DataFrame(comparison_rows).to_csv(output / 'heldout_neuron_comparisons.csv', index=False)
    np.savez_compressed(output / 'cache/neuron_predictions.npz',
                        **{f'{split}_{key}': value for split, arrays in example_predictions.items() for key, value in arrays.items()})
    return pd.DataFrame(summaries), scores, example_predictions


def run(cfg):
    require_compute()
    output = Path(cfg.output)
    if (output / 'cache/preparation_config.yaml').exists():
        previous = OmegaConf.load(output / 'cache/preparation_config.yaml')
        if OmegaConf.to_container(previous) != OmegaConf.to_container(cfg):
            raise ValueError('Prepared data configuration differs')
        table, units = pd.read_csv(output / 'trials.csv'), pd.read_csv(output / 'units.csv')
        with np.load(output / 'cache/trial_data.npz') as data:
            features = {name: data[name] for name in ['full', 'half_0', 'half_1', 'untrained']}
            counts, context_counts, speed = data['spike_counts_250ms'], data['context_population_counts'], data['speed_cm_s']
        saved = OmegaConf.load(Path(cfg.source) / 'config.yaml')
    else:
        table, units, features, counts, context_counts, speed, saved = prepare(cfg, output)
        OmegaConf.save(cfg, output / 'cache/preparation_config.yaml')
    labels, classes, full_distance, shape_distance = label_analysis(table, features, cfg, output)
    neuron_summary, neuron_scores, predictions = neuron_analysis(table, units, features, counts, context_counts, speed, cfg, output)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(checkpoint_sha256=saved.checkpoint_sha256, source_identity=saved.source_identity,
                    prepared_data_sha256=sha256(output / 'cache/trial_data.npz'),
                    trajectory='Four exact 1-second contexts ending at cue+0,+1,+2,+3 s. L2 normalize each 32D state. Full distance = mean cosine; trajectory-only subtracts trial mean then uses mean squared Euclidean distance / 2.',
                    type_neighbors='10 nearest trials in original trajectory space; reference cues 2–10 minutes away. Chance uses each query eligible-pool prevalence. Scope includes all valid trials or only those wholly supported in minutes 50–60.',
                    label_reference='Independently rotate joint choice/reward labels within each 10-minute block; preserve local prevalence and runs in retained order. 499 replicates, exploratory. BH across all 24 scope × representation × target tests.',
                    neuron_check='For each neuron, build states using the opposite anatomically/quality-stratified half of units. Retrieve train-partition reference trials only. Probe/test windows span -1 to +3 s wholly within original partitions.',
                    neuron_target='Predict sqrt(250ms spike counts), centered across bins separately per trial and unit. Score MSE reduction vs mean response of all temporally eligible train trials; this baseline already captures common cue response.',
                    controls='Rate/speed neighbors use mean firing of input units and running speed in the same four windows, empirical ranks fitted on training trials only. Known-trial-type baseline averages eligible references with the same choice × outcome, falling back to eligible mean if none.',
                    uncertainty='Query temporal-block bootstrap, conditional on fixed neighborhoods/models. Neuron examples selected on probe scores, displayed on test trials.',
                    limitation='Unit subsets are withheld from state inputs, not original model training. This is reconstruction of current activity, not future prediction. Postcue features include response/outcome; all tests exploratory in one session.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    from src.experiments.forecasting.trial_type_recurrence_plots import plot
    plot(cfg, table, units, counts, labels, classes, full_distance, shape_distance,
         neuron_summary, neuron_scores, predictions, output)
    print(labels.loc[labels.representation.isin(['state_and_trajectory', 'trajectory_only'])].to_string(index=False), flush=True)
    print(neuron_summary.to_string(index=False), flush=True)
    print(f'Saved trial-type recurrence: {output}', flush=True)
