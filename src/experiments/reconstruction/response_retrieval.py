"""Retrieve response shapes without exposing the anchor's scoring bins."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import response_masks
from src.experiments.reconstruction.joint_neighbor_response_examples import balanced_sample
from src.experiments.reconstruction.response_retrieval_plots import summarize_and_plot


METHODS = ['joint', 'smoothed_activity', 'activity_pca', 'glm', 'random']
SEARCHES = ['same_neuron', 'same_trial', 'different_both']


def normalized_rows(values):
    centered = values - values.mean(-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 1e-10)


def masked_smooth(values, available, sigma):
    """Normalize kernel exposure; fill unsupported gaps from available estimates only."""
    numerator = gaussian_filter1d(np.where(available, values, 0).astype(float), sigma, axis=-1)
    exposure = gaussian_filter1d(available.astype(float), sigma, axis=-1)
    smoothed = np.divide(numerator, exposure, out=np.full_like(numerator, np.nan), where=exposure > 1e-6)
    flattened = smoothed.reshape(-1, smoothed.shape[-1])
    time = np.arange(flattened.shape[1])
    for index in np.flatnonzero(~np.isfinite(flattened).all(1)):
        valid = np.isfinite(flattened[index])
        if valid.any():
            flattened[index] = np.interp(time, time[valid], flattened[index, valid])
    return smoothed


def response_scores(anchor_curve, candidate_curves, mask, minimum):
    a = anchor_curve[mask]
    a = a - a.mean()
    norm = np.linalg.norm(a)
    b = candidate_curves[:, mask]
    b = b - b.mean(1, keepdims=True)
    norms = np.linalg.norm(b, axis=1)
    valid = norms > 1e-10
    if norm <= 1e-10 or valid.sum() < minimum:
        return np.nan, np.nan, int(valid.sum())
    a /= norm
    b = b[valid] / norms[valid, None]
    individual = b @ a
    pooled = b.mean(0)
    pooled_norm = np.linalg.norm(pooled)
    return float(individual.mean()), float(pooled @ a / pooled_norm) if pooled_norm > 1e-10 else np.nan, int(valid.sum())


def rescore_full_window(cfg):
    """Characterize the saved neighborhoods with complete observed response shapes."""
    from src.experiments.reconstruction.retrieval_observed_examples import run as plot_examples

    benchmark = Path(cfg.output)
    output = benchmark / 'full_window'
    output.mkdir(parents=True, exist_ok=True)
    selections = pd.read_csv(benchmark / 'retrieved_neighbors.csv')
    old_scores = pd.read_csv(benchmark / 'anchor_scores.csv')
    keys = ['anchor_index', 'search', 'method']
    old_scores = old_scores.set_index(keys)
    source = Path(cfg.source) / 'glm_reconstruction_benchmark'
    units = pd.read_csv(source / 'units.csv')
    trials = pd.read_csv(source / 'validation_trials.csv')
    with np.load(source / 'cache/validation_predictions.npz') as cached:
        counts = cached['bin_counts'].astype(float).reshape(-1, 35)
    observed = gaussian_filter1d(counts, float(cfg.smoothing_ms) / 100, axis=-1)
    all_bins = np.ones(35, dtype=bool)
    rows = []
    for (anchor, search, method), group in selections.groupby(keys, sort=False):
        group = group.sort_values('rank')
        np.testing.assert_array_equal(group['rank'], np.arange(1, 11))
        neighbor = group.neighbor_index.to_numpy()
        if anchor in neighbor:
            raise ValueError('Self-neighbor detected.')
        np.testing.assert_array_equal(units.iloc[neighbor % len(units)].id, group.neighbor_unit_id)
        np.testing.assert_array_equal(trials.iloc[neighbor // len(units)].stored_trial_index,
                                      group.neighbor_stored_trial_index)
        pairwise, pooled, valid = response_scores(observed[anchor], observed[neighbor], all_bins,
                                                  int(cfg.minimum_valid_neighbors))
        # Independent Pearson calculation verifies full-window individual scores.
        direct = np.corrcoef(np.vstack([observed[anchor], observed[neighbor]]))[0, 1:]
        np.testing.assert_allclose(pairwise, np.nanmean(direct), atol=1e-12)
        previous = old_scores.loc[(anchor, search, method)]
        rows.append(dict(anchor_index=anchor, search=search, method=method,
            unit_id=previous.unit_id, stored_trial_index=previous.stored_trial_index,
            activity_range=previous.activity_range, candidates=previous.candidates,
            pairwise_r=pairwise, pooled_r=pooled, valid_neighbors=valid, scored_bins=35))
    scores = pd.DataFrame(rows)
    if len(scores) != len(old_scores):
        raise ValueError('Rescoring changed the set of retrieval queries.')
    scores.to_csv(output / 'anchor_scores.csv', index=False)
    config = OmegaConf.create(OmegaConf.to_container(cfg))
    config.neighbor_source = str(benchmark)
    config.output = str(output)
    config.score_scope = 'full_window'
    config.method = (
        'Reuses every exact saved anchor and rank-ordered neighbor list from neighbor_source; no neighbor search, '
        'model fitting, embedding changes, or example reselection. Scores all 35 observed 100ms bins spanning '
        '-0.5 to +3s for both anchor and neighbors, after Gaussian sigma100ms temporal smoothing. '
        'No scoring masks or missing-bin interpolation. Pairwise score averages full-curve Pearson r over the '
        '10 neighbors. Pooled score correlates the anchor with the average of the neighbors after each neighbor '
        'is centered and unit-norm scaled over the full window. This is descriptive representation interpretation. '
        'Original retrieval inputs and original anchor selection are retained; newly supported full-window scores '
        'are included. Every method uses the same supported anchors within each search. '
        'Anchor scores are averaged within neuron and medians taken across neurons; intervals bootstrap neurons. '
        'Example heatmaps retain the three previously displayed anchors and show full-window score inputs.')
    OmegaConf.save(config, output / 'config.yaml')
    summarize_and_plot(scores, output, config)
    plot_examples(config)
    print(output.resolve(), flush=True)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.cpu_threads))
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    original = checkpoint['config']
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    held = np.flatnonzero(trials.split.eq('validation'))
    train = np.flatnonzero(trials.split.eq('train'))
    benchmark = source / 'glm_reconstruction_benchmark'
    pd.testing.assert_series_equal(pd.read_csv(benchmark / 'validation_trials.csv').stored_trial_index,
                                  trials.iloc[held].stored_trial_index.reset_index(drop=True))
    np.testing.assert_array_equal(pd.read_csv(benchmark / 'units.csv').id, units.id)
    with np.load(benchmark / 'cache/validation_predictions.npz') as cached:
        counts = cached['bin_counts'].astype(float)
        hidden = cached['mask'].astype(bool)
        glm = cached['behavior'].astype(float)
        predicted_reference = cached['reconstruction'].copy()
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as cached:
        all_counts = cached['counts'].reshape(len(trials), len(units), 35, 5).sum(-1).astype(float)
    np.testing.assert_array_equal(all_counts[held], counts)
    all_masks = response_masks(all_counts.shape, original['masking']['fraction'],
                              original['masking']['block_bins'], original['seed'] + 10000).numpy()
    np.testing.assert_array_equal(all_masks[held], hidden)
    identities, states = assemble_latents(source, checkpoint, trials, units)
    joint, predictions = decoder_features(checkpoint, identities, states[held], cfg)
    np.testing.assert_allclose(predictions, predicted_reference, rtol=.025, atol=.025)
    del predictions, predicted_reference
    sigma = float(cfg.smoothing_ms) / 1000 / original['data']['response_bin_s']
    visible_curves = masked_smooth(counts, ~hidden, sigma)
    hidden_curves = masked_smooth(counts, hidden, sigma)
    observed_curves = gaussian_filter1d(counts, sigma, axis=-1)
    # Perturb hidden counts to confirm retrieval inputs cannot use them.
    probe = counts[:2].copy()
    probe[hidden[:2]] += 1000
    np.testing.assert_allclose(masked_smooth(probe, ~hidden[:2], sigma), visible_curves[:2])
    probe = counts[:2].copy()
    probe[~hidden[:2]] += 1000
    np.testing.assert_allclose(masked_smooth(probe, hidden[:2], sigma), hidden_curves[:2])
    pca_training = masked_smooth(all_counts[train], ~all_masks[train], sigma).reshape(-1, 35)
    supported_training = np.std(pca_training, axis=1) > 1e-10
    pca = PCA(n_components=int(cfg.pca_components), svd_solver='full')
    pca.fit(normalized_rows(pca_training[supported_training]))
    visible_vectors = normalized_rows(visible_curves.reshape(-1, 35))
    features = {'joint': joint.reshape(-1, joint.shape[-1]),
                'smoothed_activity': visible_vectors,
                'activity_pca': pca.transform(visible_vectors),
                'glm': normalized_rows(gaussian_filter1d(glm, sigma, axis=-1).reshape(-1, 35))}
    del all_counts, pca_training, joint
    n_trials, n_units = counts.shape[:2]
    neuron = np.tile(np.arange(n_units), n_trials)
    trial = np.repeat(np.arange(n_trials), n_units)
    visible_spikes = (counts * ~hidden).sum(-1).ravel()
    visible_exposure = (~hidden).sum(-1).ravel()
    estimated_spikes = visible_spikes * 35 / visible_exposure
    activity_range = np.select([estimated_spikes <= 5, estimated_spikes <= 20], ['low', 'medium'], default='high')
    eligible = (visible_spikes >= cfg.minimum_visible_spikes) & (np.std(visible_curves.reshape(-1, 35), axis=1) > 1e-10)
    hidden_flat = hidden.reshape(-1, 35)
    eligible_anchors = eligible & (hidden_flat.sum(-1) >= cfg.minimum_hidden_bins)
    rng = np.random.default_rng(int(cfg.seed))
    anchors = np.concatenate([balanced_sample(np.flatnonzero(eligible_anchors & (activity_range == group)),
                                               neuron, int(cfg.anchors_per_activity_range), rng)
                              for group in ['low', 'medium', 'high']])
    anchor_table = pd.DataFrame({'point_index': anchors, 'unit_id': units.id.to_numpy()[neuron[anchors]],
        'stored_trial_index': trials.iloc[held].stored_trial_index.to_numpy()[trial[anchors]],
        'activity_range': activity_range[anchors], 'visible_spikes': visible_spikes[anchors],
        'estimated_full_window_spikes': estimated_spikes[anchors],
        'hidden_bins': hidden_flat[anchors].sum(-1)})
    anchor_table.to_csv(output / 'anchors.csv', index=False)
    vectors = {key: torch.tensor(value, dtype=torch.float64, device=cfg.device) for key, value in features.items()}
    observed_flat = observed_curves.reshape(-1, 35)
    hidden_response = hidden_curves.reshape(-1, 35)
    records, retrievals = [], []
    for counter, anchor in enumerate(anchors):
        distances = {method: ((value - value[anchor]) ** 2).sum(1).cpu().numpy()
                     for method, value in vectors.items()}
        searches = {'same_neuron': (neuron == neuron[anchor]) & (trial != trial[anchor]),
                    'same_trial': (neuron != neuron[anchor]) & (trial == trial[anchor]),
                    'different_both': (neuron != neuron[anchor]) & (trial != trial[anchor])}
        for search, allowed in searches.items():
            pool = np.flatnonzero(eligible & allowed)
            if len(pool) < cfg.neighbors:
                continue
            for method in METHODS:
                if method == 'random':
                    near = rng.choice(pool, int(cfg.neighbors), replace=False)
                else:
                    near = pool[np.argsort(distances[method][pool], kind='stable')[:cfg.neighbors]]
                if np.any(near == anchor):
                    raise ValueError('Anchor was retrieved as its own neighbor.')
                pairwise, pooled, valid = response_scores(hidden_response[anchor], observed_flat[near],
                                                          hidden_flat[anchor], cfg.minimum_valid_neighbors)
                common = dict(anchor_index=int(anchor), unit_id=int(units.iloc[neuron[anchor]].id),
                              stored_trial_index=int(trials.iloc[held[trial[anchor]]].stored_trial_index),
                              activity_range=activity_range[anchor], search=search, method=method)
                records.append(dict(common, pairwise_r=pairwise, pooled_r=pooled,
                                    valid_neighbors=valid, candidates=len(pool)))
                retrievals.extend(dict(common, rank=rank + 1, neighbor_index=int(index),
                    neighbor_unit_id=int(units.iloc[neuron[index]].id),
                    neighbor_stored_trial_index=int(trials.iloc[held[trial[index]]].stored_trial_index))
                    for rank, index in enumerate(near))
        if (counter + 1) % 100 == 0:
            print(f'Scored {counter + 1}/{len(anchors)} anchors.', flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(output / 'anchor_scores.csv', index=False)
    pd.DataFrame(retrievals).to_csv(output / 'retrieved_neighbors.csv', index=False)
    cfg.checkpoint_epoch = int(checkpoint['epoch'])
    cfg.pca_retained_variance = float(pca.explained_variance_ratio_.sum())
    cfg.method = (
        'Both anchors and candidates are from the 79 original validation trials; no retraining. '
        'Fixed original validation masks exclude anchor scoring counts from all retrieval inputs. '
        'Smoothing is Gaussian sigma 100ms on 100ms bins, kernel exposure normalized separately for visible and hidden counts; '
        'unsupported gaps use interpolation from available estimates only. No averaging adjacent trials. '
        'Joint retrieval uses original 256D Euclidean distance. Activity and GLM retrieval use centered unit-norm curves; '
        'PCA uses eight unwhitened PCs fitted to visible-only normalized training curves. Behavior GLM predictions use the original training fit. '
        'Candidate eligibility uses at least one visible spike and nonflat visible response. Anchor sampling balances neurons within visible-count-derived activity ranges '
        '(exposure-adjusted whole-window count <=5, >5 to20, >20); at least eight hidden bins. '
        'Random neighbors are uniform in the same eligible search pool, not behavior/time matched. '
        'Scores compare the anchor hidden-only smoothed response with full observed smoothed neighbor responses at anchor-hidden bin positions only. '
        'Candidate observed responses are references, not independent hidden-only targets. '
        'Pairwise score is mean Pearson correlation across neighbors; pooled score correlates the mean centered unit-norm neighbor shape with the anchor. '
        'At least eight nonflat neighbors required. Undefined scores remain missing. '
        'Methods are compared on identical supported anchors within each search. Aggregate anchors within neuron, then show the median across neurons. '
        '95% intervals bootstrap neuron summaries, conditional on this session and fitted model; shared trials are not independent session replication. '
        'The original validation set selected the checkpoint, so this is a validation analysis rather than a new untouched test set.')
    OmegaConf.save(cfg, output / 'config.yaml')
    summarize_and_plot(scores, output, cfg)
    print(output.resolve(), flush=True)
