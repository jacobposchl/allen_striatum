"""Fit behavioral sequence readouts and compare neurons by response trajectories."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import linkage, leaves_list, cut_tree
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
import torch

from src.experiments.reconstruction.behavior_sequence_data import (
    SEQUENCE_FEATURES, NODES, load_histories, context_design, pair_responses)
from src.experiments.reconstruction.task_latent_predictor import (
    FEATURES, residual_targets, sufficient_statistics, fit_model, predict, score)
from src.experiments.reconstruction.neuron_task_effects import cosine


def fit_readout(original, frame, trials, neuron, features, fit, penalties):
    unique = trials.loc[trials.split.isin(penalties['splits']), features].to_numpy()
    mean, scale = unique.mean(0), np.maximum(unique.std(0), 1e-8)
    x = (frame[features].to_numpy()-mean)/scale
    y, nuisance = residual_targets(original, frame, fit)
    stats = sufficient_statistics(x, y, neuron, fit)
    model = fit_model(stats, penalties['shared'], penalties['neuron'])
    return dict(model=model, mean=mean, scale=scale, nuisance=nuisance, features=features), x, y


def profiles(bundle, contexts):
    model = bundle['model']
    z = (contexts-bundle['mean'])/bundle['scale']
    # Center each depth independently so the tree emphasizes choice/history contrasts.
    for depth in [1, 2, 3]:
        mask = np.array([len(node)==depth for node in NODES])
        z[mask] -= z[mask].mean(0)
    full = np.einsum('kp,npd->nkd', z, model['slopes'])
    deviation = full-z @ model['shared']
    return full.astype(np.float32), deviation.astype(np.float32)


def tune(original, frame, trials, neuron, cfg):
    train, val = [np.flatnonzero(frame.split.eq(s)) for s in ['train', 'validation']]
    features = SEQUENCE_FEATURES
    unique = trials.loc[trials.split.eq('train'), features].to_numpy()
    mean, scale = unique.mean(0), np.maximum(unique.std(0), 1e-8)
    x = (frame[features].to_numpy()-mean)/scale
    y, _ = residual_targets(original, frame, train)
    stats = sufficient_statistics(x, y, neuron, train)
    baseline = stats['ymean'][neuron[val]]
    records = []
    for shared in cfg.shared_penalties:
        for deviation in cfg.neuron_penalties:
            model = fit_model(stats, shared, deviation)
            metrics = score(y[val], predict(model, x[val], neuron[val]), baseline)
            records.append(dict(shared_penalty=shared, neuron_penalty=deviation, **metrics))
    table = pd.DataFrame(records)
    best = table.loc[table.latent_mse.idxmin()]
    return float(best.shared_penalty), float(best.neuron_penalty), table


def stability(original, frame, trials, neuron, bundle, contexts, cfg):
    rng = np.random.default_rng(cfg.seed)
    scores, deviations = [], []
    for repeat in range(cfg.split_repeats):
        assignment = {}
        for session, group in trials.loc[trials.split.ne('test')].groupby('session'):
            blocks = rng.permutation(group.time_block.unique())
            assignment.update({(session, block): int(i >= len(blocks)//2) for i, block in enumerate(blocks)})
        pair_half = np.array([assignment.get((s, b), -1) for s, b in zip(frame.session, frame.time_block)])
        trial_half = np.array([assignment.get((s, b), -1) for s, b in zip(trials.session, trials.time_block)])
        values, residuals = [], []
        for half in [0, 1]:
            fit = np.flatnonzero(pair_half == half)
            unique = trials.loc[trial_half == half, SEQUENCE_FEATURES].to_numpy()
            mean, scale = unique.mean(0), np.maximum(unique.std(0), 1e-8)
            x = (frame[SEQUENCE_FEATURES].to_numpy()-mean)/scale
            y, _ = residual_targets(original, frame, fit)
            fraction = len(fit)/frame.split.ne('test').sum()
            model = fit_model(sufficient_statistics(x, y, neuron, fit),
                              bundle['model']['shared_penalty']*fraction,
                              bundle['model']['neuron_penalty']*fraction)
            full, dev = profiles(dict(model=model, mean=mean, scale=scale), contexts)
            values.append(full.reshape(len(full), -1)); residuals.append(dev.reshape(len(dev), -1))
        scores.append(cosine(*values)); deviations.append(cosine(*residuals))
        print(f'Stability {repeat+1}/{cfg.split_repeats}: full {np.nanmedian(scores[-1]):.3f}; neuron deviation {np.nanmedian(deviations[-1]):.3f}', flush=True)
    return np.stack(scores), np.stack(deviations)


def test_sequence_means(source, trials, units, bundle, raw_model, decoder, cfg):
    """Compare condition contrasts using all supported held-out trial responses."""
    leaves = NODES[-8:]
    predicted = np.full((len(units), 8, 35), np.nan)
    observed, direct = predicted.copy(), predicted.copy()
    counts = np.zeros((len(units), 8), int)
    for session, indices in units.groupby('session').indices.items():
        selected = trials.loc[trials.session.eq(session) & trials.split.eq('test') & trials.sequence_same_block & trials.path3.ne('')]
        source_units = pd.read_csv(source/'recordings'/session/'units.csv')
        with np.load(source/'cache'/f'{session}.npz') as data:
            spikes = data['counts'].sum(-1)
        records = []
        for index in indices:
            unit = units.iloc[index]
            local = pd.Index(source_units.id).get_loc(unit.unit_id)
            t = selected.loc[spikes[selected.trial_row, local] > 1].copy()
            t['unit_id'], t['neuron_index'] = unit.unit_id, index
            t['firing_rate_hz'] = spikes[t.trial_row, local]/3.5
            records.append(t)
        frame = pd.concat(records, ignore_index=True)
        raw = pair_responses(source, frame, bundle['nuisance'], decoder)
        x = (frame[SEQUENCE_FEATURES].to_numpy()-bundle['mean'])/bundle['scale']
        neuron = frame.neuron_index.to_numpy()
        latent = predict(bundle['model'], x, neuron) @ decoder.T
        raw_prediction = predict(raw_model, x, neuron)
        for (index, node), rows in frame.groupby(['neuron_index', 'path3']).indices.items():
            j = leaves.index(node)
            counts[index, j] = len(rows)
            if len(rows) >= cfg.minimum_test_trials:
                observed[index, j] = raw[rows].mean(0)
                predicted[index, j] = latent[rows].mean(0)
                direct[index, j] = raw_prediction[rows].mean(0)
    metrics = []
    for index in range(len(units)):
        good = counts[index] >= cfg.minimum_test_trials
        if good.sum() < 4: continue
        curves = []
        for array in [predicted, observed, direct]:
            v = array[index, good].copy()
            # Equal weight per supported sequence. This removes constant neuron offsets.
            v -= v.mean(0, keepdims=True)
            curves.append(gaussian_filter1d(v, 1, axis=-1))
        p, o, r = curves
        denominator = np.square(o).sum()
        metrics.append(dict(neuron_index=index, supported_sequences=int(good.sum()), test_trials=int(counts[index, good].sum()),
                            latent_cosine=float(cosine(p.ravel(), o.ravel())), raw_cosine=float(cosine(r.ravel(), o.ravel())),
                            latent_r2=1-np.square(o-p).sum()/denominator,
                            raw_r2=1-np.square(o-r).sum()/denominator))
    return predicted, observed, direct, counts, pd.DataFrame(metrics)


def organize_profiles(units, full, deviation, decoded, output, cfg):
    flat = full.reshape(len(full), -1).astype(float)
    norms = np.linalg.norm(flat, axis=1)
    if np.any(norms < 1e-12): raise ValueError('Zero trajectory profile')
    normalized = flat/norms[:, None]
    ward = linkage(normalized, method='ward', optimal_ordering=True)
    order = leaves_list(ward)
    diagnostics = []
    for count in [2, 3, 4, 6, 8, 12]:
        labels = cut_tree(ward, n_clusters=count).ravel()
        diagnostics.append(dict(clusters=count, cosine_silhouette=silhouette_score(normalized, labels, metric='cosine')))
    pd.DataFrame(diagnostics).to_csv(output/'hierarchy_diagnostics.csv', index=False)
    mixing = []
    for name, values in [('Joint latent', full), ('Joint neuron deviation', deviation), ('Decoded response', decoded)]:
        vectors = values.reshape(len(values), -1)
        neighbors = NearestNeighbors(n_neighbors=cfg.neighbor_count+1, metric='cosine').fit(vectors).kneighbors(vectors, return_distance=False)
        neighbors = np.stack([row[row != i][:cfg.neighbor_count] for i, row in enumerate(neighbors)])
        for field in ['session', 'animal', 'cell_type', 'region']:
            labels = units[field].to_numpy()
            frequencies = pd.Series(labels).value_counts()
            mixing.append(dict(profile=name, metadata=field, same_fraction=float((labels[neighbors] == labels[:, None]).mean()),
                               chance=float(np.mean([(frequencies[v]-1)/(len(labels)-1) for v in labels]))))
    pd.DataFrame(mixing).to_csv(output/'profile_neighbor_mixing.csv', index=False)
    units.iloc[order].assign(hierarchy_row=np.arange(len(order))).to_csv(output/'ordered_neurons.csv', index=False)
    np.savez_compressed(output/'cache/profile_hierarchy.npz', linkage=ward, order=order, normalized=normalized)
    return ward, order, normalized, pd.DataFrame(mixing)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'cache').mkdir(); (output/'checkpoints').mkdir()
    OmegaConf.save(cfg, output/'config.yaml'); torch.set_num_threads(cfg.cpu_threads)
    predictor = source/'latent_residualization/task_latent_predictor'
    original_bundle = joblib.load(predictor/'checkpoints/task_latent_predictor.joblib')
    units = original_bundle['neurons'].copy()
    trials = load_histories(source, predictor)
    trials.to_csv(output/'trial_histories_and_splits.csv', index=False)
    metadata = pd.read_csv(source/'latent_residualization/joint_coordinates.csv')
    frame = metadata.merge(trials, on=['session', 'trial_row', 'stored_trial_index'], validate='many_to_one', sort=False)
    pd.testing.assert_frame_equal(frame[metadata.columns], metadata)
    frame = frame.merge(units[['session', 'unit_id', 'neuron_index']], on=['session', 'unit_id'], validate='many_to_one', sort=False)
    neuron = frame.neuron_index.to_numpy()
    with np.load(source/'latent_residualization/cache/joint_residuals.npz') as data:
        original = data['original']
    print(f'{len(units)} neurons; {len(frame)} latent pairs; valid three-choice histories {trials.path3.ne("").sum()}/{len(trials)}', flush=True)
    shared, deviation, tuning = tune(original, frame, trials, neuron, cfg)
    tuning.to_csv(output/'validation_regularization.csv', index=False)
    print(f'Validation-selected penalties: shared={shared:g}, neuron={deviation:g}', flush=True)
    fit, test = np.flatnonzero(frame.split.ne('test')), np.flatnonzero(frame.split.eq('test'))
    bundle, x, y = fit_readout(original, frame, trials, neuron, SEQUENCE_FEATURES, fit,
                             dict(splits=['train', 'validation'], shared=shared, neuron=deviation))
    bundle['neurons'] = units
    joblib.dump(bundle, output/'checkpoints/sequence_readout.joblib')
    baseline = bundle['model']['ymean'][neuron[test]]
    base = original_bundle['models']['Shared + neuron-specific']
    base_x = (frame[FEATURES].to_numpy()-original_bundle['feature_mean'])/original_bundle['feature_scale']
    metrics = [dict(model='Original one-trial history', **score(y[test], predict(base, base_x[test], neuron[test]), baseline)),
               dict(model='Two-trial history + sequence interactions', **score(y[test], predict(bundle['model'], x[test], neuron[test]), baseline))]
    pd.DataFrame(metrics).to_csv(output/'latent_test_metrics.csv', index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    decoder = saved['model']['decoder.4.weight'].numpy()
    contexts, coverage = context_design(trials, SEQUENCE_FEATURES, cfg)
    coverage.to_csv(output/'sequence_coverage.csv', index=False)
    pd.DataFrame(contexts, index=NODES, columns=SEQUENCE_FEATURES).rename_axis('node').to_csv(output/'common_contexts.csv')
    full, dev = profiles(bundle, contexts)
    full_stability, dev_stability = stability(original, frame, trials, neuron, bundle, contexts, cfg)
    raw = pair_responses(source, frame, bundle['nuisance'], decoder)
    raw_model = fit_model(sufficient_statistics(x, raw, neuron, fit), shared, deviation)
    predicted, observed, direct, counts, validation = test_sequence_means(source, trials, units, bundle, raw_model, decoder, cfg)
    validation = validation.merge(units, on='neuron_index', validate='one_to_one')
    validation.to_csv(output/'heldout_sequence_metrics.csv', index=False)
    unit_metrics = units.assign(profile_split_cosine=np.median(full_stability, axis=0),
                                deviation_split_cosine=np.median(dev_stability, axis=0))
    unit_metrics.to_csv(output/'neuron_profile_stability.csv', index=False)
    decoded = gaussian_filter1d(full @ decoder.T, 1, axis=-1)
    ward, order, normalized, mixing = organize_profiles(units, full, dev, decoded, output, cfg)
    np.savez_compressed(output/'cache/sequence_profiles.npz', joint=full, neuron_deviation=dev, decoded=decoded,
                        full_stability=full_stability, deviation_stability=dev_stability,
                        heldout_prediction=predicted, heldout_observed=observed, heldout_raw_prediction=direct,
                        heldout_counts=counts, nodes=np.array(NODES))
    summary = pd.DataFrame([dict(neurons=len(units), evaluated_neurons=len(validation),
        median_full_split_cosine=float(unit_metrics.profile_split_cosine.median()),
        median_deviation_split_cosine=float(unit_metrics.deviation_split_cosine.median()),
        median_heldout_cosine=validation.latent_cosine.median(), median_direct_spike_cosine=validation.raw_cosine.median(),
        median_heldout_r2=validation.latent_r2.median(), median_direct_spike_r2=validation.raw_r2.median())])
    summary.to_csv(output/'summary.csv', index=False)
    from src.experiments.reconstruction.behavior_sequence_plots import plot
    plot(output, units, trials, contexts, decoded, full, ward, order, normalized, unit_metrics,
         validation, predicted, observed, direct, counts, coverage, cfg)
    (output/'methods.txt').write_text(
        'Readout extension only; no reconstruction/NuCLR retraining. Same original blocked train/validation/test assignments.\n'
        'Full H5 trial audit precedes history selection: source rows must be consecutive; invalid/nonresponse trials invalidate tree paths.\n'
        'Features: original 12 + lag2 choice/outcome/known response and all pair/triple interactions of current/previous/lag2 choices.\n'
        'Histories precede current trial; labels LLR mean two previous left choices followed by the current right choice.\n'
        'Validation selects shared and neuron ridge penalties from a grid; final refit on training+validation. Test targets never fit nuisance or readout.\n'
        'Tree nodes average feature vectors of observed matching fitting contexts equally across sessions with >=10 examples; >=4 sessions required.\n'
        'Linear predictions at mean features equal averages of predictions; no synthetic task-feature combinations used. All neurons share these contexts.\n'
        'Depths 1/2 marginalize unspecified earlier choices; outcomes/timing/probabilities follow the observed contexts. This is an observational tree, not a controlled causal effect or simulated recurrent trajectory.\n'
        'Subtract equal-node mean separately within each depth; profiles omit neuron intercepts and emphasize deviations across choice paths.\n'
        'Neuron hierarchy: Ward Euclidean linkage on L2-normalized flattened 14-node x 256D joint profiles; cosine similarity displayed. No final cluster count declared.\n'
        'Three disjoint fitting-block half comparisons independently refit nuisance/scaling/readout; penalties scaled by available pair count. Common context design fixed from fitting data.\n'
        'Heldout curves: ALL >1-spike test neuron-trials whose three constituent selected trials lie in one split/block. >=4 trials/sequence and >=4 sequences/neuron.\n'
        'Predictions use actual held-out covariates, then average within neuron/sequence. Observed raw normalized responses receive the fitting nuisance correction through the decoder.\n'
        'Remove across-supported-sequence mean separately for predicted, observed, and direct-spike curves; compare equal-weight sequence contrasts after sigma100ms smoothing.\n'
        'Matched direct-spike ridge uses exactly the same fitting pairs, covariates and selected penalties. No benchmark retuning on test.\n'
        'Groups of neurons are descriptive; stability is not statistical significance. Representation was learned on this cohort, so this validates the readout, not unseen-session representation generalization.\n')
    print(summary.to_string(index=False), flush=True)
    print(mixing.to_string(index=False), flush=True)
    print(f'Saved: {output}', flush=True)
