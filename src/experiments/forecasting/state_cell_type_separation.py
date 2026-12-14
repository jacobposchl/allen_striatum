"""State-dependent separation of recorded D1 and D2 groups, tested on held-out trials."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording
from src.models.population_forecast import PopulationForecastNuCLR
from src.experiments.forecasting.cue_trial import cue_counts
from src.experiments.forecasting.neuron_geometry_data import extract
from src.experiments.forecasting.neuron_geometry_recurrence import graphs, bootstrap_reduction, empirical_rank_control


def separation(embeddings, labels):
    """Between-type cosine distance minus equally weighted within-type distances.

    `labels` is [label assignments, units], with 1 for D1 and 0 for D2.
    Sums of normalized embeddings give the exact means over distinct unit pairs.
    """
    x = embeddings.astype(float)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    flat = x.transpose(2, 0, 1, 3).reshape(x.shape[2], -1)
    labels = np.asarray(labels, float)
    n1, n2 = labels.sum(1), (1-labels).sum(1)
    if np.any(np.minimum(n1, n2) < 2):
        raise ValueError('At least two recorded units of each type are needed')
    first = (labels @ flat).reshape(len(labels), len(x), 2, x.shape[-1])
    second = ((1-labels) @ flat).reshape(first.shape)
    between = 1 - np.sum(first*second, axis=-1)/(n1*n2)[:, None, None]
    within_first = 1 - (np.sum(first**2, axis=-1)-n1[:, None, None])/(n1*(n1-1))[:, None, None]
    within_second = 1 - (np.sum(second**2, axis=-1)-n2[:, None, None])/(n2*(n2-1))[:, None, None]
    return between - .5*(within_first+within_second)


def extract_separate(cfg, table, units):
    source, output = Path(cfg.source), Path(cfg.output)
    cache = output / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    saved = OmegaConf.load(source / 'config.yaml')
    if sha256(Path(saved.checkpoint)) != saved.checkpoint_sha256:
        raise ValueError('Checkpoint changed')
    labeled = np.flatnonzero(units.label.isin(['D1', 'D2']))
    unlabeled = np.flatnonzero(units.label.eq('Unlabeled'))
    if np.intersect1d(labeled, unlabeled).size or min(len(labeled), len(unlabeled)) == 0:
        raise ValueError('Need disjoint labeled and unlabeled neuron populations')
    provenance = dict(checkpoint_sha256=saved.checkpoint_sha256, source_identity=saved.source_identity,
                      trials_sha256=sha256(source/'coordinates.csv'),
                      labeled_source_rows=units.source_unit_row.iloc[labeled].tolist(),
                      selector_source_rows=units.source_unit_row.iloc[unlabeled].tolist())
    manifest = cache / 'extraction.yaml'
    if manifest.exists() and all((cache/f'{name}.npz').exists() for name in ['trained', 'untrained']):
        if OmegaConf.to_container(OmegaConf.load(manifest)) != provenance:
            raise ValueError('Extraction cache differs from source')
        return labeled, unlabeled
    checkpoint = torch.load(saved.checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(checkpoint['config'])
    with Recording(saved.recording) as recording:
        if recording.identity != saved.source_identity:
            raise ValueError('Recording changed')
        counts = cue_counts(recording, units, table.goCue_start_time.to_numpy(), training.model.time_bins,
                            training.bin_size_s)
    windows = counts.reshape(len(table), len(units), 2, 50).transpose(0, 2, 1, 3).reshape(-1, len(units), 50)
    torch.set_num_threads(cfg.cpu_threads)
    for name in ['trained', 'untrained']:
        torch.manual_seed(training.seed)
        model = PopulationForecastNuCLR(**OmegaConf.to_container(training.model)).to(cfg.device).eval()
        if name == 'trained':
            model.load_state_dict(checkpoint['model'], strict=True)
        print(f'{name}: states from {len(unlabeled)} unlabeled units; geometry from {len(labeled)} D1/D2 units', flush=True)
        state, unused = extract(model, windows, unlabeled, cfg)
        del unused
        unused, embedding = extract(model, windows, labeled, cfg)
        np.savez_compressed(cache/f'{name}.npz', dynamic=state.reshape(len(table), 2, -1),
                            embedding=embedding.reshape(len(table), 2, len(labeled), -1))
        del model, embedding, unused
    OmegaConf.save(OmegaConf.create(provenance), manifest)
    return labeled, unlabeled


def label_assignments(units, rates, fit, cfg):
    """Permute fixed unit labels within anatomy, sorting class and training-rate tertiles."""
    units = units.copy().reset_index(drop=True)
    units['training_rate_hz'] = rates[fit].mean(axis=(0, 1))
    units['rate_bin'] = -1
    for _, group in units.groupby(['ccf_acronym', 'decoder_label'], sort=True):
        rank = group.training_rate_hz.rank(method='first')
        units.loc[group.index, 'rate_bin'] = pd.qcut(rank, min(3, len(group)), labels=False).to_numpy()
    labels = units.label.eq('D1').to_numpy(int)
    rng = np.random.default_rng(cfg.seed)
    assignments = [labels]
    for _ in range(cfg.label_permutations):
        permuted = labels.copy()
        for _, group in units.groupby(['ccf_acronym', 'decoder_label', 'rate_bin'], sort=True):
            ids = group.index.to_numpy()
            permuted[ids] = labels[rng.permutation(ids)]
        assignments.append(permuted)
    return np.asarray(assignments), units


def recurrence(table, selectors, targets, cfg, output):
    summary, predictions, pair_rows = [], [], []
    for name, distance in selectors.items():
        query, neighbors, weights, _, _ = graphs(table, distance, 'test_to_train', cfg)
        groups = table.temporal_block.to_numpy()[query]
        target_name = 'trained_separate' if name == 'rate_speed' else name
        for phase, column in [('both', None), ('pre', 0), ('post', 1)]:
            target = targets[target_name].mean(1) if column is None else targets[target_name][:, column]
            difference = abs(target[query, None]-target[None])
            observed = np.take_along_axis(difference, neighbors, axis=1).mean(1)
            baseline = (difference*weights).sum(1)
            low, high = bootstrap_reduction(observed, baseline, groups, cfg)
            predicted = target[neighbors].mean(1)
            random_prediction = weights @ target
            error, random_error = (target[query]-predicted)**2, (target[query]-random_prediction)**2
            error_low, error_high = bootstrap_reduction(error, random_error, groups, cfg)
            summary.append(dict(method=name, phase=phase, test_trials=len(query),
                                neighbor_absolute_difference=observed.mean(), random_absolute_difference=baseline.mean(),
                                difference_reduction=1-observed.sum()/baseline.sum(), ci_low=low, ci_high=high,
                                prediction_mse_reduction=1-error.sum()/random_error.sum(),
                                prediction_ci_low=error_low, prediction_ci_high=error_high,
                                test_mean_separation=target[query].mean()))
            for j, q in enumerate(query):
                predictions.append(dict(method=name, phase=phase, stored_trial_index=int(table.stored_trial_index.iloc[q]),
                                        temporal_block=int(groups[j]), actual=target[q], prediction=predicted[j],
                                        random_prediction=random_prediction[j], neighbor_difference=observed[j],
                                        random_difference=baseline[j]))
        pair_rows.extend(dict(method=name, query_trial=int(table.stored_trial_index.iloc[q]),
                              neighbor_trial=int(table.stored_trial_index.iloc[r]), rank=k+1)
                         for q, nn in zip(query, neighbors) for k, r in enumerate(nn))
    pd.DataFrame(predictions).to_csv(output/'heldout_predictions.csv', index=False)
    pd.DataFrame(pair_rows).to_csv(output/'neighbors.csv', index=False)
    result = pd.DataFrame(summary)
    result.to_csv(output/'recurrence_scores.csv', index=False)
    return result


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    previous = source/'neuron_geometry_recurrence'
    table = pd.read_csv(source/'coordinates.csv')
    units = pd.read_csv(previous/'units.csv')
    with np.load(previous/'cache/behavior_controls.npz') as cache:
        rates, speed = cache['rates'], cache['speed']
    fit = np.flatnonzero(table.partition.eq('train'))
    labeled, unlabeled = extract_separate(cfg, table, units)
    assignments, labeled_units = label_assignments(units.iloc[labeled], rates[:, :, labeled], fit, cfg)
    labeled_units.to_csv(output/'labeled_units.csv', index=False)
    selectors, targets = {}, {}
    for name in ['trained', 'untrained']:
        with np.load(output/f'cache/{name}.npz') as cache:
            dynamic, embedding = cache['dynamic'], cache['embedding']
        key = f'{name}_separate'
        selectors[key] = pairwise_distances(dynamic.reshape(len(table), -1), metric='cosine')
        targets[key] = separation(embedding, assignments[:1])[0]
        if name == 'trained':
            shuffled_scores = separation(embedding, assignments)
            # Regional analyses use the same fixed label groups, evaluated separately.
            for region in ['CP', 'ACB']:
                mask = labeled_units.ccf_acronym.eq(region).to_numpy()
                targets[f'trained_{region}'] = separation(embedding[:, :, mask], assignments[:1, mask])[0]
    with np.load(previous/'cache/trained_full.npz') as cache:
        dynamic, embedding = cache['dynamic'], cache['embedding'][:, :, labeled]
    selectors['trained_full'] = pairwise_distances(dynamic.reshape(len(table), -1), metric='cosine')
    targets['trained_full'] = separation(embedding, assignments[:1])[0]
    control = np.column_stack([rates[:, :, unlabeled].mean(-1), speed])
    selectors['rate_speed'] = pairwise_distances(empirical_rank_control(control, fit))
    for region in ['CP', 'ACB']:
        selectors[f'trained_{region}'] = selectors['trained_separate']
    for name, target in targets.items():
        table[f'{name}_pre_separation'], table[f'{name}_post_separation'] = target.T
    for label in ['D1', 'D2']:
        mask = units.label.eq(label).to_numpy()
        table[f'{label}_silent_fraction'] = (rates[:, :, mask] == 0).mean(axis=(1, 2))
    table.to_csv(output/'trial_separation.csv', index=False)
    scores = recurrence(table, selectors, targets, cfg, output)
    query, neighbors, weights, _, _ = graphs(table, selectors['trained_separate'], 'test_to_train', cfg)
    null_rows = []
    for phase, index in [('both', None), ('pre', 0), ('post', 1)]:
        values = shuffled_scores.mean(-1) if index is None else shuffled_scores[:, :, index]
        for i, target in enumerate(values):
            discrepancy = abs(target[query, None]-target[None])
            observed = np.take_along_axis(discrepancy, neighbors, axis=1).mean(1)
            baseline = (discrepancy*weights).sum(1)
            null_rows.append(dict(assignment=i, phase=phase, mean_separation=target[query].mean(),
                                  trial_sd=target[query].std(), difference_reduction=1-observed.sum()/baseline.sum()))
    null = pd.DataFrame(null_rows)
    null.to_csv(output/'label_permutation_reference.csv', index=False)
    tests = []
    for phase, group in null.groupby('phase', sort=False):
        observed = group.loc[group.assignment.eq(0)].iloc[0]
        reference = group.loc[group.assignment.ne(0)]
        for metric in ['mean_separation', 'trial_sd', 'difference_reduction']:
            tests.append(dict(phase=phase, metric=metric, observed=observed[metric],
                              reference_median=reference[metric].median(),
                              tail=(1+np.sum(reference[metric]>=observed[metric]-1e-12))/(len(reference)+1)))
    tests = pd.DataFrame(tests)
    order = np.argsort(tests['tail'].to_numpy())
    q = np.minimum.accumulate((tests['tail'].to_numpy()[order]*len(tests)/np.arange(1, len(tests)+1))[::-1])[::-1].clip(0, 1)
    tests.loc[tests.index[order], 'q_bh'] = q
    tests.to_csv(output/'label_specificity.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(label_source='Recorded predicted_cell_type field; includes SUA and MUA, not independent molecular confirmation',
                    separation='mean D1-D2 cosine distance minus 0.5*(mean distinct D1-D1 distance + mean distinct D2-D2 distance)',
                    primary='Trained state from 194 unlabeled units; embeddings from separate forward pass of 124 D1/D2 units; before/after cue 1 s each',
                    recurrence='88 original test queries vs 301 original encoder-training references; signed lag-matched random expectation; k=10, 2-10 min',
                    null='Fixed unit labels permuted within CP/ACB x SUA/MUA x training-rate tertiles; labels never define trial neighbors; 9 exploratory tests BH adjusted',
                    uncertainty='Pointwise test-block bootstrap conditional on fixed encoder/reference pool; neurons were not held out from original encoder training',
                    extraction_sha256=sha256(output/'cache/extraction.yaml'))
    OmegaConf.save(OmegaConf.create(settings), output/'config.yaml')
    from src.experiments.forecasting.state_cell_type_plots import plot_results
    plot_results(table, scores, null, output)
    print(scores.loc[scores.phase.eq('both')].round(4).to_string(index=False), flush=True)
    print(tests.round(4).to_string(index=False), flush=True)
    print(f'Saved: {output}', flush=True)
