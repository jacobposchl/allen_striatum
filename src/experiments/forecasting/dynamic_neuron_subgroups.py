"""Training-only subgroup discovery, probe selection, and held-out state recurrence."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.neuron_geometry_recurrence import graphs, bootstrap_reduction
from src.experiments.forecasting.state_cell_type_separation import separation


def candidate_groups(embedding, trials, global_distance, cfg):
    """Cluster the average training-state cosine matrix; canonicalize complementary groups."""
    normalized = embedding[trials].astype(float)
    normalized /= np.linalg.norm(normalized, axis=-1, keepdims=True)
    distance = (1-normalized @ normalized.swapaxes(-1, -2)).mean(axis=(0, 1))
    distance = np.maximum((distance+distance.T)/2, 0)
    np.fill_diagonal(distance, 0)
    groups, provenance, seen = [], [], set()
    for criterion, matrix in [('raw', distance), ('relative_to_usual', distance-global_distance)]:
        condensed = squareform(matrix, checks=False)
        # A common off-diagonal shift preserves average-linkage ordering and lets
        # us cluster relative distance changes even though these are not a metric.
        condensed -= min(0, condensed.min())
        tree = linkage(condensed, method='average')
        for k in cfg.neuron_cluster_counts:
            labels = cut_tree(tree, n_clusters=int(k)).ravel()
            for cluster in np.unique(labels):
                membership = labels == cluster
                # Separation is symmetric between group and complement. Represent the
                # smaller group, breaking equal-size ties by the first unit's membership.
                if membership.sum() > len(membership)/2 or (membership.sum()*2 == len(membership) and membership[0]):
                    membership = ~membership
                key = tuple(np.flatnonzero(membership))
                if len(key) < cfg.minimum_group_units or key in seen:
                    continue
                seen.add(key)
                groups.append(membership)
                provenance.append(dict(criterion=criterion, cluster_count=int(k), cluster=int(cluster), units=int(membership.sum())))
    if not groups:
        raise ValueError('No neuron groups meet the minimum size')
    return np.asarray(groups), provenance


def state_contrast(values, states, preferred, times, cfg):
    """For each trial, compare its fixed group's separation with nearby other-state trials."""
    values = np.atleast_2d(values)
    lag = abs(times[:, None]-times[None])
    eligible = ((lag >= cfg.minimum_trial_gap_s) & (lag <= cfg.maximum_trial_gap_s)
                & (states[None] != preferred))
    selected = (states == preferred) & (eligible.sum(1) > 0)
    if selected.sum() < cfg.minimum_state_trials:
        return np.full(len(values), np.nan), np.array([], int), np.empty((len(values), 0))
    query = np.flatnonzero(selected)
    weights = eligible[query]/eligible[query].sum(1, keepdims=True)
    differences = values[:, query] - values @ weights.T
    return differences.mean(1), query, differences


def contrast_interval(differences, groups, cfg):
    blocks = np.unique(groups)
    sums = np.array([[differences[groups == b].sum(), np.sum(groups == b)] for b in blocks])
    weights = np.random.default_rng(cfg.seed).multinomial(
        len(blocks), np.ones(len(blocks))/len(blocks), cfg.bootstrap_repeats)
    totals = weights @ sums
    return np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])


def activity_adjusted(values, rates, membership, fit, blocks, cfg):
    """Remove rate/silence associations using a model fitted only on encoder-training trials."""
    predictors = np.column_stack([
        np.log1p(rates[:, :, membership].mean(-1)), np.log1p(rates[:, :, ~membership].mean(-1)),
        (rates[:, :, membership] == 0).mean(-1), (rates[:, :, ~membership] == 0).mean(-1)])
    estimator = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), Ridge())
    search = GridSearchCV(estimator, {'ridge__alpha': list(cfg.ridge_alphas)}, cv=LeaveOneGroupOut(),
                          scoring='neg_mean_squared_error', error_score='raise', n_jobs=1)
    search.fit(predictors[fit], values[fit], groups=blocks[fit])
    prediction = search.predict(predictors)
    return values-prediction, prediction, search.best_params_['ridge__alpha']


def neighbor_reference(output, source, cfg):
    """Shift held-out separation traces, keeping discovered groups and training references fixed."""
    output, source = Path(output), Path(source)
    table = pd.read_csv(source/'trials.csv')
    groups = pd.read_csv(output/'groups.csv')
    traces = pd.read_csv(output/'trial_group_separation.csv')
    recurrence = pd.read_csv(output/'neighbor_recurrence.csv')
    specificity = pd.read_csv(output/'state_specificity.csv')
    references = []
    for (model, half), selected_groups in groups.groupby(['model', 'selector_half'], sort=True):
        with np.load(source/f'cache/{model}_half_{half}.npz') as cache:
            dynamic = cache['dynamic'].reshape(len(table), -1)
        distance = pairwise_distances(dynamic.astype(float), metric='cosine')
        query, neighbors, weights, _, _ = graphs(table, distance, 'test_to_train', cfg)
        blocks = table.temporal_block.to_numpy()[query]
        rng = np.random.default_rng(cfg.seed)
        permutations = []
        for _ in range(cfg.label_shift_repeats):
            ids = np.arange(len(query))
            for block in np.unique(blocks):
                indices = np.flatnonzero(blocks == block)
                ids[indices] = np.roll(indices, rng.integers(len(indices)))
            permutations.append(ids)
        for group in selected_groups.itertuples():
            rows = traces.loc[traces.group_id.eq(group.group_id)]
            if not np.array_equal(rows.stored_trial_index, table.stored_trial_index):
                raise ValueError('Group trace rows differ from original trials')
            for version, column in [('raw', 'separation'), ('activity_adjusted', 'adjusted_separation')]:
                target = rows[column].to_numpy()
                index = recurrence.index[recurrence.group_id.eq(group.group_id) & recurrence.version.eq(version)][0]
                original = recurrence.loc[index, 'difference_reduction']
                observed = abs(target[query, None]-target[neighbors]).mean(1)
                baseline = (abs(target[query, None]-target[None])*weights).sum(1)
                np.testing.assert_allclose(original, 1-observed.sum()/baseline.sum(), atol=1e-10)
                null = []
                for repeat, permutation in enumerate(permutations):
                    shifted = target[query][permutation]
                    a = abs(shifted[:, None]-target[neighbors]).mean(1)
                    b = (abs(shifted[:, None]-target[None])*weights).sum(1)
                    value = 1-a.sum()/b.sum()
                    null.append(value)
                    references.append(dict(group_id=group.group_id, version=version, repeat=repeat,
                                           difference_reduction=value))
                recurrence.loc[index, 'neighbor_shift_tail'] = (1+np.sum(np.asarray(null)>=original-1e-12))/(len(null)+1)
    # One exploratory family includes both kinds of recurrence claim, both
    # encoders, and raw/adjusted scores, instead of selecting favorable tests.
    p = np.r_[specificity.state_shift_tail.to_numpy(), recurrence.neighbor_shift_tail.to_numpy()]
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1].clip(0, 1)
    q = np.empty(len(p))
    q[order] = adjusted
    specificity['state_shift_q_bh'] = q[:len(specificity)]
    recurrence['neighbor_shift_q_bh'] = q[len(specificity):]
    specificity.to_csv(output/'state_specificity.csv', index=False)
    recurrence.to_csv(output/'neighbor_recurrence.csv', index=False)
    pd.DataFrame(references).to_csv(output/'neighbor_shift_reference.csv', index=False)


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'cache').mkdir()
    table = pd.read_csv(source/'trials.csv')
    units = pd.read_csv(source/'units.csv')
    with np.load(source/'cache/behavior_controls.npz') as cache:
        all_rates = cache['rates']
    fit = np.flatnonzero(table.partition.eq('train'))
    probe = np.flatnonzero(table.partition.eq('probe'))
    test = np.flatnonzero(table.partition.eq('test'))
    times, blocks = table.goCue_start_time.to_numpy(), table.temporal_block.to_numpy()
    discoveries, members, summaries, recurrence_rows, trial_rows, candidate_rows, shift_rows = [], [], [], [], [], [], []
    cache_arrays = {}
    for model_name in ['trained', 'untrained']:
        for selector_half in [0, 1]:
            target_half = 1-selector_half
            direction = f'{model_name}_selector{selector_half}'
            with np.load(source/f'cache/{model_name}_half_{selector_half}.npz') as cache:
                dynamics = cache['dynamic'].reshape(len(table), -1).astype(float)
                selector_units = cache['unit_indices']
            with np.load(source/f'cache/{model_name}_half_{target_half}.npz') as cache:
                embeddings, target_units = cache['embedding'], cache['unit_indices']
            if np.intersect1d(selector_units, target_units).size:
                raise ValueError('Selector and target neurons must be disjoint')
            normalized = dynamics/np.linalg.norm(dynamics, axis=1, keepdims=True)
            state_model = KMeans(n_clusters=cfg.state_clusters, n_init=20, random_state=cfg.seed).fit(normalized[fit])
            states = state_model.predict(normalized)
            cache_arrays[f'{direction}_states'] = states
            cache_arrays[f'{direction}_centers'] = state_model.cluster_centers_
            distances = pairwise_distances(dynamics, metric='cosine')
            queries, neighbors, weights, _, _ = graphs(table, distances, 'test_to_train', cfg)
            if not np.array_equal(queries, test):
                raise ValueError('Unexpected test query order')
            target_rates = all_rates[:, :, target_units]
            normalized_embeddings = embeddings[fit].astype(float)
            normalized_embeddings /= np.linalg.norm(normalized_embeddings, axis=-1, keepdims=True)
            global_distance = (1-normalized_embeddings @ normalized_embeddings.swapaxes(-1, -2)).mean(axis=(0, 1))
            del normalized_embeddings
            # Rotations preserve local state counts and runs in each held-out segment.
            rng = np.random.default_rng(cfg.seed)
            permutations = []
            for _ in range(cfg.label_shift_repeats):
                ids = np.arange(len(test))
                for block in np.unique(blocks[test]):
                    indices = np.flatnonzero(blocks[test] == block)
                    ids[indices] = np.roll(indices, rng.integers(len(indices)))
                permutations.append(ids)
            for state in range(cfg.state_clusters):
                state_fit = fit[states[fit] == state]
                groups, origins = candidate_groups(embeddings, state_fit, global_distance, cfg)
                values = separation(embeddings, groups.astype(int)).mean(-1)
                probe_effect, _, _ = state_contrast(values[:, probe], states[probe], state, times[probe], cfg)
                if not np.isfinite(probe_effect).all():
                    raise ValueError(f'Insufficient probe support for {direction} state {state}')
                winner = int(np.argmax(probe_effect))
                membership = groups[winner]
                group_id = f'{direction}_state{state}'
                for i, origin in enumerate(origins):
                    candidate_rows.append(dict(group_id=group_id, candidate=i, **origin,
                                               probe_state_effect=probe_effect[i], selected=i == winner))
                raw = values[winner]
                adjusted, nuisance, alpha = activity_adjusted(raw, target_rates, membership, fit, blocks, cfg)
                selected_units = units.iloc[target_units[membership]]
                discoveries.append(dict(group_id=group_id, model=model_name, selector_half=selector_half,
                                        target_half=target_half, state=state, group_units=int(membership.sum()),
                                        discovery_criterion=origins[winner]['criterion'],
                                        other_units=int((~membership).sum()), candidates=len(groups),
                                        train_state_trials=len(state_fit), probe_state_trials=int(np.sum(states[probe] == state)),
                                        test_state_trials=int(np.sum(states[test] == state)),
                                        probe_state_effect=probe_effect[winner], nuisance_alpha=alpha,
                                        CP=int(selected_units.ccf_acronym.eq('CP').sum()),
                                        ACB=int(selected_units.ccf_acronym.eq('ACB').sum()),
                                        SUA=int(selected_units.decoder_label.eq('sua').sum()),
                                        MUA=int(selected_units.decoder_label.eq('mua').sum()),
                                        D1=int(selected_units.label.eq('D1').sum()), D2=int(selected_units.label.eq('D2').sum()),
                                        training_rate_hz=target_rates[fit][:, :, membership].mean(),
                                        training_silent_fraction=(target_rates[fit][:, :, membership] == 0).mean()))
                for i, unit_index in enumerate(target_units):
                    members.append(dict(group_id=group_id, unit_index=int(unit_index), member=bool(membership[i]),
                                        source_unit_row=int(units.source_unit_row.iloc[unit_index]),
                                        unit_id=str(units.unit_id.iloc[unit_index])))
                for i in range(len(table)):
                    trial_rows.append(dict(group_id=group_id, stored_trial_index=int(table.stored_trial_index.iloc[i]),
                                           partition=table.partition.iloc[i], temporal_block=int(blocks[i]),
                                           time_s=times[i], state=int(states[i]), preferred_state=state,
                                           separation=raw[i], adjusted_separation=adjusted[i], activity_prediction=nuisance[i]))
                for version, target in [('raw', raw), ('activity_adjusted', adjusted)]:
                    effect, selected, differences = state_contrast(target[test], states[test], state, times[test], cfg)
                    if not np.isfinite(effect[0]):
                        raise ValueError(f'Insufficient test support for {group_id}')
                    low, high = contrast_interval(differences[0], blocks[test][selected], cfg)
                    null = []
                    for repeat, permutation in enumerate(permutations):
                        value, _, _ = state_contrast(target[test], states[test][permutation], state, times[test], cfg)
                        if np.isfinite(value[0]):
                            null.append(value[0])
                            shift_rows.append(dict(group_id=group_id, version=version, repeat=repeat, effect=value[0]))
                    if len(null) < .9*cfg.label_shift_repeats:
                        raise ValueError('Too few valid state-shift comparisons')
                    tail = (1+np.sum(np.asarray(null) >= effect[0]-1e-12))/(len(null)+1)
                    summaries.append(dict(group_id=group_id, model=model_name, version=version,
                                          test_queries=len(selected), state_effect=effect[0], ci_low=low, ci_high=high,
                                          state_shift_tail=tail, valid_shifts=len(null),
                                          state_mean=target[test][selected].mean(),
                                          matched_other_state_mean=target[test][selected].mean()-effect[0]))
                    discrepancy = abs(target[test, None]-target[None])
                    observed = np.take_along_axis(discrepancy, neighbors, axis=1).mean(1)
                    baseline = (discrepancy*weights).sum(1)
                    rlow, rhigh = bootstrap_reduction(observed, baseline, blocks[test], cfg)
                    recurrence_rows.append(dict(group_id=group_id, model=model_name, version=version,
                                                difference_reduction=1-observed.sum()/baseline.sum(),
                                                ci_low=rlow, ci_high=rhigh, neighbor_difference=observed.mean(),
                                                random_difference=baseline.mean()))
                print(f'{group_id}: {membership.sum()} units; probe state contrast {probe_effect[winner]:.4f}', flush=True)
    summaries = pd.DataFrame(summaries)
    # One family covers both trained/untrained controls and raw/adjusted state contrasts.
    order = np.argsort(summaries.state_shift_tail.to_numpy())
    q = np.minimum.accumulate((summaries.state_shift_tail.to_numpy()[order]*len(summaries)/np.arange(1, len(summaries)+1))[::-1])[::-1].clip(0, 1)
    summaries.loc[summaries.index[order], 'state_shift_q_bh'] = q
    discoveries = pd.DataFrame(discoveries)
    discoveries.to_csv(output/'groups.csv', index=False)
    pd.DataFrame(members).to_csv(output/'memberships.csv', index=False)
    summaries.to_csv(output/'state_specificity.csv', index=False)
    pd.DataFrame(recurrence_rows).to_csv(output/'neighbor_recurrence.csv', index=False)
    pd.DataFrame(trial_rows).to_csv(output/'trial_group_separation.csv', index=False)
    pd.DataFrame(candidate_rows).to_csv(output/'candidate_selection.csv', index=False)
    pd.DataFrame(shift_rows).to_csv(output/'state_shift_reference.csv', index=False)
    np.savez_compressed(output/'cache/state_models.npz', **cache_arrays)
    neighbor_reference(output, source, cfg)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(source_extraction_sha256=sha256(source/'cache/extraction.yaml'),
                    states='KMeans on normalized 64D pre/post dynamic states fitted on 301 training trials, independently per selector half',
                    discovery='Average-linkage on within-state mean neuron distances and changes relative to training mean; cluster counts 2-6; groups >=8 neurons; canonicalize complements',
                    selection='For each state select largest matched-other-state separation contrast on 89 probe trials; freeze memberships before test evaluation',
                    primary='Same fixed group tested on 88 test trials; preferred state versus other-state test trials 2-10 min away; selector/target halves encoded separately',
                    separation='Mean between-group cosine distance minus equally weighted within-group distances; average pre/post phases',
                    activity_adjustment='Training-only quadratic ridge model of group/complement mean log rate and silent fractions, separately pre/post; leave-one-training-block-out alpha selection',
                    neighbor_recurrence='Absolute separation difference to k=10 nearest training states vs signed-lag-matched random expectation',
                    inference='Exploratory query-block bootstrap; state-label and test-target rotations within temporal segments; BH across all 64 state/neighbor tests; reused encoder and cohort are not independent animal validation',
                    labels='D1/D2, anatomy and sorting are descriptive only; none define groups')
    OmegaConf.save(OmegaConf.create(settings), output/'config.yaml')
    from src.experiments.forecasting.dynamic_subgroup_plots import plot_results
    plot_results(output)
    summaries = pd.read_csv(output/'state_specificity.csv')
    print(summaries.loc[summaries.model.eq('trained')].round(4).to_string(index=False), flush=True)
    print(f'Saved neuron subgroup discovery: {output}', flush=True)
