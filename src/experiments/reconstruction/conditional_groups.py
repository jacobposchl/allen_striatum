"""Training-defined trial contexts and response templates, checked on hidden validation bins."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from src.experiments.reconstruction.pooled_data import CONDITIONS, load_cached
from src.experiments.reconstruction.validation_data import validation_records
from src.experiments.reconstruction.conditional_group_plots import make_figures


def fit_contexts(states, train, minutes, count, seed):
    model = KMeans(n_clusters=count, n_init=50, random_state=seed).fit(states[train])
    labels = model.predict(states)
    order = np.argsort([np.median(minutes[train & (labels == k)]) for k in range(count)])
    remap = np.argsort(order)
    return remap[labels], model


def masked_mean(values, mask):
    denominator = mask.sum(axis=0)
    return np.divide((values * mask).sum(axis=0), denominator,
                     out=np.full(values.shape[1:], np.nan, dtype=float), where=denominator > 0)


def score_predictions(targets, mask, predictions, trials, units, cfg):
    """Equal trial weight; uncertainty resamples the ten held-out time blocks."""
    records, unit_records = [], []
    errors = {}
    for name, prediction in predictions.items():
        squared = (targets - prediction) ** 2 * mask
        errors[name] = squared.sum((1, 2)) / mask.sum((1, 2))
        unit_mse = squared.sum((0, 2)) / mask.sum((0, 2))
        unit_records.extend(dict(unit_id=int(unit), predictor=name, mse=float(mse))
                            for unit, mse in zip(units.id, unit_mse))
    segments = trials.time_segment.to_numpy()
    blocks = np.unique(segments)
    rng = np.random.default_rng(cfg.seed)
    samples = rng.choice(blocks, (cfg.bootstrap_samples, len(blocks)))
    block_errors = {name: np.array([values[segments == b].sum() for b in blocks])
                    for name, values in errors.items()}
    sizes = np.array([(segments == b).sum() for b in blocks])
    sample_indices = np.searchsorted(blocks, samples)
    for name, values in errors.items():
        resampled = block_errors[name][sample_indices].sum(1) / sizes[sample_indices].sum(1)
        baseline = block_errors['Training mean'][sample_indices].sum(1) / sizes[sample_indices].sum(1)
        gain = 100 * (1 - resampled / baseline)
        low, high = np.quantile(gain, [.025, .975])
        records.append(dict(predictor=name, hidden_mse=values.mean(),
                            improvement_percent=100 * (1 - values.mean() / errors['Training mean'].mean()),
                            gain_low=low, gain_high=high))
    scores = pd.DataFrame(records)
    return scores, pd.DataFrame(unit_records), pd.DataFrame(errors, index=trials.stored_trial_index)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    train_cfg = OmegaConf.create(checkpoint['config'])
    if checkpoint['epoch'] != train_cfg.epochs:
        raise ValueError('Cached decoder predictions must correspond to the best checkpoint')
    record = load_cached(train_cfg, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    if checkpoint['unit_ids'] != units.id.astype(int).tolist() or checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint and metadata orders do not match')
    train = trials.split.eq('train').to_numpy()
    held = ~train
    targets = record['targets'].numpy()
    prediction = np.empty_like(targets)
    states = np.empty((len(trials), train_cfg.model.state_dim), dtype=np.float32)
    for folder, selected in [('training', train), ('validation', held)]:
        directory = source / folder
        prediction[selected] = np.load(directory / 'cache' / f'{checkpoint["recording"]}_diagnostic_reconstruction.npy')
        with np.load(directory / 'epochs' / f'epoch_{checkpoint["epoch"]:02d}' / f'{checkpoint["recording"]}_embeddings.npz') as data:
            states[selected] = data['trial_latents']
    if not np.isfinite(prediction).all() or not np.isfinite(states).all():
        raise ValueError('Nonfinite model outputs')
    # Reuse the original evaluation masks rather than sampling new masks for saved predictions.
    split_records = validation_records(record, train_cfg)
    mask = np.empty(targets.shape, dtype=bool)
    mask[train] = split_records['train']['diagnostic_mask'].numpy()
    mask[held] = split_records['validation']['diagnostic_mask'].numpy()
    minutes = trials.onset_s.to_numpy() / 60
    contexts, context_model = fit_contexts(states, train, minutes, cfg.trial_groups, cfg.seed)
    # Context averages use training predictions only; each neuron-context has equal clustering weight.
    curves = np.stack([prediction[train & (contexts == g)].mean(0) for g in range(cfg.trial_groups)])
    flat_curves = curves.reshape(-1, targets.shape[-1])
    response_model = KMeans(n_clusters=cfg.response_groups, n_init=50,
                            random_state=cfg.seed).fit(flat_curves)
    order = np.argsort(response_model.cluster_centers_.mean(1))
    remap = np.argsort(order)
    templates = response_model.cluster_centers_[order]
    labels = remap[response_model.labels_].reshape(cfg.trial_groups, len(units)).T
    neuron_order = leaves_list(linkage(labels, method='average', metric='hamming', optimal_ordering=True))
    stability = []
    for repeat in range(cfg.stability_repeats):
        seed = cfg.seed + repeat + 1
        alternate = KMeans(n_clusters=cfg.trial_groups, n_init=10, random_state=seed).fit_predict(states[train])
        alternate_response = KMeans(n_clusters=cfg.response_groups, n_init=10, random_state=seed).fit_predict(flat_curves)
        stability.append(dict(seed=seed, trial_adjusted_rand=adjusted_rand_score(contexts[train], alternate),
                              response_adjusted_rand=adjusted_rand_score(labels.T.ravel(), alternate_response)))
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    pd.DataFrame(stability).to_csv(output / 'initialization_stability.csv', index=False)
    context_info = []
    for group in range(cfg.trial_groups):
        chosen = contexts == group
        item = dict(context=group + 1, train_trials=int((chosen & train).sum()),
                    heldout_trials=int((chosen & held).sum()), median_minute=np.median(minutes[chosen & train]),
                    mean_bout_duration=trials.loc[chosen & train, 'bout_duration_s'].mean())
        for condition in CONDITIONS:
            item[condition] = (trials.loc[chosen & train, 'condition'] == condition).mean()
        context_info.append(item)
    context_info = pd.DataFrame(context_info)
    if context_info.heldout_trials.min() < 3:
        print('NOTE: Some trial contexts have fewer than three held-out trials.', flush=True)
    trials = trials.copy()
    trials['context'] = contexts + 1
    trials.to_csv(output / 'trial_contexts.csv', index=False)
    context_info.to_csv(output / 'context_summary.csv', index=False)
    memberships = units[['id', 'ccf_acronym', 'label']].rename(columns={'id': 'unit_id'}).copy()
    for group in range(cfg.trial_groups):
        memberships[f'context_{group + 1}'] = labels[:, group] + 1
    memberships['distinct_response_groups'] = [len(np.unique(row)) for row in labels]
    memberships['display_rank'] = np.argsort(neuron_order) + 1
    memberships['context_variation_rms'] = np.sqrt(np.mean((curves - curves.mean(0)) ** 2, axis=(0, 2)))
    memberships.to_csv(output / 'neuron_memberships.csv', index=False)
    times = train_cfg.data.response_start_s + (np.arange(targets.shape[-1]) + .5) * train_cfg.data.response_bin_s
    pd.DataFrame(templates.T, index=times, columns=[f'R{k + 1}' for k in range(cfg.response_groups)]).rename_axis(
        'seconds_from_bout_onset').to_csv(output / 'response_templates.csv')
    # Freeze neuron-context labels before using held-out responses. Observed curves contain hidden bins only.
    template_observed, template_prediction, bands, counts = [], [], [], []
    rng = np.random.default_rng(cfg.seed)
    for group in range(cfg.response_groups):
        membership = labels[:, contexts[held]].T == group
        weights = mask[held] & membership[..., None]
        numerator = (targets[held] * weights).sum(1)
        denominator = weights.sum(1)
        template_observed.append(numerator.sum(0) / np.maximum(denominator.sum(0), 1))
        context_predictions = curves[contexts[held]]
        template_prediction.append((context_predictions * weights).sum((0, 1)) / np.maximum(denominator.sum(0), 1))
        segments = trials.loc[held, 'time_segment'].to_numpy()
        block_num = np.stack([numerator[segments == s].sum(0) for s in np.unique(segments)])
        block_den = np.stack([denominator[segments == s].sum(0) for s in np.unique(segments)])
        samples = rng.integers(0, len(block_num), (cfg.bootstrap_samples, len(block_num)))
        boot = block_num[samples].sum(1) / np.maximum(block_den[samples].sum(1), 1)
        bands.append(np.quantile(boot, [.025, .975], axis=0))
        counts.append(dict(response_group=group + 1, neuron_context_pairs=int((labels == group).sum()),
                           heldout_neuron_trials=int(membership.sum()),
                           template_mean=float(templates[group].mean()),
                           template_peak_s=float(times[np.argmax(templates[group])]),
                           template_trough_s=float(times[np.argmin(templates[group])])))
    pd.DataFrame(counts).to_csv(output / 'response_group_summary.csv', index=False)
    context_observed = np.stack([masked_mean(targets[held & (contexts == g)], mask[held & (contexts == g)])
                                  for g in range(cfg.trial_groups)])
    train_mean = targets[train].mean(0)
    choice_mean = np.stack([targets[train & trials.condition.eq(c).to_numpy()].mean(0) for c in CONDITIONS])
    decoder_choice_mean = np.stack([prediction[train & trials.condition.eq(c).to_numpy()].mean(0) for c in CONDITIONS])
    condition_index = np.array([CONDITIONS.index(c) for c in trials.loc[held, 'condition']])
    raw_contexts = np.stack([targets[train & (contexts == g)].mean(0) for g in range(cfg.trial_groups)])
    scores, unit_scores, trial_scores = score_predictions(targets[held], mask[held], {
        'Training mean': train_mean,
        'Choice/outcome mean': choice_mean[condition_index],
        'Observed context mean': raw_contexts[contexts[held]],
        'Decoder global mean': prediction[train].mean(0),
        'Decoder choice/outcome mean': decoder_choice_mean[condition_index],
        'Decoder context mean': curves[contexts[held]],
        'Full trial decoder': prediction[held],
    }, trials.loc[held], units, cfg)
    scores.to_csv(output / 'heldout_prediction_scores.csv', index=False)
    unit_scores.to_csv(output / 'heldout_unit_scores.csv', index=False)
    trial_scores.rename_axis('stored_trial_index').to_csv(output / 'heldout_trial_scores.csv')
    curve_rows = []
    for g in range(cfg.trial_groups):
        for u, unit in enumerate(units.id):
            curve_rows.extend(dict(context=g + 1, unit_id=int(unit), time_s=float(t), response_group=int(labels[u, g] + 1),
                                   predicted=float(p), observed_heldout=float(o))
                              for t, p, o in zip(times, curves[g, u], context_observed[g, u]))
    pd.DataFrame(curve_rows).to_csv(output / 'conditional_response_curves.csv', index=False)
    make_figures(output, cfg, trials, units, states, train, contexts, context_info, labels, neuron_order,
                 curves, context_observed, templates, times, np.array(template_observed),
                 np.array(template_prediction), np.array(bands), scores, memberships)
    print(context_info.to_string(index=False), flush=True)
    print(scores.to_string(index=False), flush=True)
    print(f'Neurons with >1 response group: {(memberships.distinct_response_groups > 1).sum()}/{len(units)}', flush=True)
    print(pd.DataFrame(stability).mean().to_string(), flush=True)
    print(f'COMPLETED: {output / "index.html"}', flush=True)
