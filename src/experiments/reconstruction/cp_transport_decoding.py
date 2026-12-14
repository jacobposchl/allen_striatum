"""Nested neuron-held-out decoding from condition-matched trial-cloud distances."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed, parallel_config
from omegaconf import OmegaConf
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.cell_type_decoding import nested_predict
from src.experiments.reconstruction.cloud_transport import condition_distances
from src.experiments.reconstruction.cp_contrast_decoding import load_features
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import CONDITIONS


def extract_clouds(source, cfg):
    features, _, metadata = load_features(source / 'cell_type_decoding')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    folder = source / 'recordings' / checkpoint['recording']
    units, trials = pd.read_csv(folder / 'units.csv'), pd.read_csv(folder / 'trials.csv')
    selected = units.ccf_acronym.eq('CP') & units.label.isin(['D1', 'D2'])
    np.testing.assert_array_equal(metadata.id, units.loc[selected, 'id'])
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    clouds = [joint[trials.condition.eq(c).to_numpy()][:, selected.to_numpy()].transpose(1, 0, 2).copy()
              for c in CONDITIONS]
    means = np.stack([x.mean(1) for x in clouds], axis=1)
    contrast = .5 * (means[:, 0] + means[:, 1] - means[:, 2] - means[:, 3])
    np.testing.assert_allclose(contrast, features['joint_outcome'], rtol=1e-4, atol=1e-5)
    digest = hashlib.sha256()
    for cloud in clouds:
        digest.update(cloud.tobytes())
    print(f'Epoch {checkpoint["epoch"]}: {len(metadata)} CP neurons; condition counts {[x.shape[1] for x in clouds]}.', flush=True)
    return clouds, features['joint_outcome'], metadata, digest.hexdigest()


def build_distances(clouds, fingerprint, cfg, output):
    cache = output / 'cache'
    center = np.stack([x.astype(float).mean(1) for x in clouds]).mean(0)
    matrices, descriptions, checks = [], [], []
    for centered in [False, True]:
        for metric in ['euclidean', 'cosine']:
            name = f'{"centered" if centered else "original"}_{metric}'
            condition_centroids, condition_transport = [], []
            for condition, cloud in zip(CONDITIONS, clouds):
                path = cache / f'{name}_{condition}.npz'
                if path.exists():
                    with np.load(path) as saved:
                        if str(saved['fingerprint']) != fingerprint:
                            raise ValueError('Transport cache does not match the current joint representation.')
                        centroid, transport = saved['centroid'], saved['transport']
                else:
                    values = cloud.astype(float) - (center[:, None] if centered else 0)
                    centroid, transport = condition_distances(values, metric, cfg)
                    np.savez_compressed(path, centroid=centroid, transport=transport,
                                        fingerprint=fingerprint)
                condition_centroids.append(centroid)
                condition_transport.append(transport)
                checks.append(dict(condition=condition, mode=name, trials=cloud.shape[1],
                                   min_ot_minus_centroid=float((transport - centroid).min()),
                                   max_self_cost=float(transport.diagonal().max())))
                print(f'  {name}: {condition} complete.', flush=True)
            # Square root of mean cost: identical convention for OT and centroids.
            matrices.append(np.sqrt(np.maximum(np.mean(condition_centroids, axis=0), 0)))
            descriptions.append(dict(method=f'centroid_{name}', metric=metric, centered=centered))
            matrices.append(np.sqrt(np.maximum(np.mean(condition_transport, axis=0), 0)))
            descriptions.append(dict(method=f'ot_{name}', metric=metric, centered=centered))
    pd.DataFrame(checks).to_csv(output / 'solver_checks.csv', index=False)
    result = np.stack(matrices)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite distances.')
    np.testing.assert_allclose(result, result.transpose(0, 2, 1), atol=1e-8)
    np.testing.assert_allclose(result.diagonal(axis1=1, axis2=2), 0, atol=1e-6)
    return result, descriptions


def candidates_for(descriptions, cfg):
    candidates = [dict(**d, matrix=i, neighbors=int(k)) for i, d in enumerate(descriptions) for k in cfg.neighbors]
    groups = {name: np.array([i for i, c in enumerate(candidates) if c['method'] == name])
              for name in dict.fromkeys(c['method'] for c in candidates)}
    for kind in ['centroid', 'ot']:
        groups[f'{kind}_selected'] = np.array([i for i, c in enumerate(candidates) if c['method'].startswith(kind)])
    return candidates, groups


def neighbor_probabilities(distances, labels, train, test, cfg):
    if np.intersect1d(train, test).size:
        raise ValueError('A test neuron cannot be its own training neighbor.')
    values = distances[:, test][:, :, train]
    order = np.argsort(values, axis=-1, kind='stable')
    nearest = np.take_along_axis(values, order, axis=-1)
    positive = labels[train][order]
    weights = 1 / np.maximum(nearest, 1e-8)
    pos = np.cumsum(weights * positive, axis=-1) / (labels[train] == 1).sum()
    neg = np.cumsum(weights * (1 - positive), axis=-1) / (labels[train] == 0).sum()
    k = np.asarray(cfg.neighbors, dtype=int) - 1
    probability = pos[..., k] / (pos[..., k] + neg[..., k])
    # Matrix-major, then neighbor-count-major ordering matches candidates_for.
    return probability.transpose(0, 2, 1).reshape(-1, len(test))


def auc_rows(labels, probabilities):
    positive = labels == 1
    n = positive.sum()
    ranks = rankdata(probabilities, method='average', axis=1)
    return (ranks[:, positive].sum(1) - n * (n + 1) / 2) / (n * (~positive).sum())


def nested_distances(distances, labels, groups, cfg, seed):
    strata = np.array([f'CP_{y}' for y in labels])
    predictions = {name: np.full(len(labels), np.nan) for name in groups}
    folds = np.full(len(labels), -1)
    choices = []
    outer = StratifiedKFold(int(cfg.outer_folds), shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(labels)), strata)):
        folds[test] = fold
        inner = StratifiedKFold(int(cfg.inner_folds), shuffle=True, random_state=seed + fold + 1)
        score = np.zeros(len(distances) * len(cfg.neighbors))
        for fit, validation in inner.split(np.zeros(len(train)), strata[train]):
            probabilities = neighbor_probabilities(distances, labels, train[fit], train[validation], cfg)
            score += auc_rows(labels[train[validation]], probabilities) / cfg.inner_folds
        probabilities = neighbor_probabilities(distances, labels, train, test, cfg)
        for name, eligible in groups.items():
            best = eligible[np.argmax(score[eligible])]
            predictions[name][test] = probabilities[best]
            choices.append(dict(method=name, fold=fold, candidate=best, inner_auc=score[best]))
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Incomplete out-of-fold predictions.')
    return predictions, folds, choices


def permute_one(index, distances, labels, groups, cfg):
    seed = int(cfg.seed) + 10000 + index
    shuffled = np.random.default_rng(seed).permutation(labels)
    with threadpool_limits(limits=1):
        predictions, _, _ = nested_distances(distances, shuffled, groups, cfg, seed)
    return [dict(permutation=index, method=name, auc=roc_auc_score(shuffled, p)) for name, p in predictions.items()]


def evaluate(distances, descriptions, outcome, metadata, cfg, output):
    labels = metadata.label.eq('D2').to_numpy(dtype=int)
    candidates, groups = candidates_for(descriptions, cfg)
    pd.DataFrame(candidates).to_csv(output / 'candidates.csv', index=False)
    scores, predictions, choices = [], [], []
    for repeat in range(int(cfg.split_repeats)):
        seed = int(cfg.seed) + repeat
        probability, folds, selected = nested_distances(distances, labels, groups, cfg, seed)
        with threadpool_limits(limits=1):
            linear, linear_folds, _ = nested_predict({'linear_outcome': outcome}, labels, metadata.ccf_acronym.to_numpy(), cfg, seed)
        np.testing.assert_array_equal(folds, linear_folds)
        probability.update(linear)
        for name, p in probability.items():
            scores.append(dict(repeat=repeat, method=name, auc=roc_auc_score(labels, p),
                               balanced_accuracy=balanced_accuracy_score(labels, p >= .5)))
            predictions.extend(dict(repeat=repeat, method=name, unit_id=int(unit), true_d2=int(y),
                                    probability_d2=score, fold=int(fold))
                               for unit, y, score, fold in zip(metadata.id, labels, p, folds))
        choices.extend(dict(**item, repeat=repeat) for item in selected)
        print(f'CV {repeat + 1}/{cfg.split_repeats}: linear={scores[-1]["auc"]:.3f}; '
              f'OT={roc_auc_score(labels, probability["ot_selected"]):.3f}; '
              f'centroid={roc_auc_score(labels, probability["centroid_selected"]):.3f}', flush=True)
    scores = pd.DataFrame(scores)
    prior = pd.read_csv(Path(cfg.source) / 'cp_contrast_decoding/split_scores.csv')
    prior = prior[prior.feature.eq('joint_outcome')].sort_values('repeat')
    np.testing.assert_allclose(scores[scores.method.eq('linear_outcome')].auc, prior.auc, atol=1e-12)
    scores.to_csv(output / 'split_scores.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'neuron_predictions.csv', index=False)
    pd.DataFrame(choices).to_csv(output / 'selected_parameters.csv', index=False)
    summary = scores.groupby('method').agg(auc_mean=('auc', 'mean'), auc_min=('auc', 'min'),
        auc_max=('auc', 'max'), balanced_accuracy_mean=('balanced_accuracy', 'mean'))
    summary['auc_primary'] = scores[scores.repeat.eq(0)].set_index('method').auc
    rows = []
    with parallel_config(backend='loky', inner_max_num_threads=1):
        tasks = Parallel(n_jobs=int(cfg.jobs), return_as='generator')(
            delayed(permute_one)(i, distances, labels, groups, cfg) for i in range(int(cfg.permutations)))
        for i, result in enumerate(tasks):
            rows.extend(result)
            if (i + 1) % 50 == 0:
                print(f'Label permutations: {i + 1}/{cfg.permutations}', flush=True)
    # Reuse the exact prior linear null: same neuron order, seed, folds, C grid.
    old_cfg = OmegaConf.load(Path(cfg.source) / 'cp_contrast_decoding/config.yaml')
    for key in ['seed', 'outer_folds', 'inner_folds', 'regularization', 'permutations']:
        if cfg[key] != old_cfg[key]:
            raise ValueError(f'Prior linear permutation settings differ: {key}')
    old_null = pd.read_csv(Path(cfg.source) / 'cp_contrast_decoding/permutation_scores.csv')
    old_null = old_null[old_null.feature.eq('joint_outcome')][['permutation', 'auc']].assign(method='linear_outcome')
    null = pd.concat([pd.DataFrame(rows), old_null], ignore_index=True)
    null.to_csv(output / 'permutation_scores.csv', index=False)
    maximum = null.groupby('permutation').auc.max()
    for name in summary.index:
        observed = summary.loc[name, 'auc_primary']
        distribution = null.loc[null.method.eq(name), 'auc']
        summary.loc[name, 'p_permutation'] = (1 + (distribution >= observed).sum()) / (1 + len(distribution))
        summary.loc[name, 'p_familywise'] = (1 + (maximum >= observed).sum()) / (1 + len(maximum))
    summary.to_csv(output / 'summary.csv')
    wide = scores.pivot(index='repeat', columns='method', values='auc')
    delta = pd.DataFrame(dict(ot_minus_linear=wide.ot_selected - wide.linear_outcome,
                             ot_minus_centroid=wide.ot_selected - wide.centroid_selected))
    delta.to_csv(output / 'paired_auc_changes.csv')
    print(summary.to_string(), flush=True)
    return summary, scores


def plot_results(summary, scores, output, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    order = ['linear_outcome', 'centroid_selected', 'ot_selected',
             'centroid_original_euclidean', 'ot_original_euclidean',
             'centroid_centered_euclidean', 'ot_centered_euclidean',
             'centroid_original_cosine', 'ot_original_cosine',
             'centroid_centered_cosine', 'ot_centered_cosine']
    names = ['Outcome mean · linear probe', 'Centroids · settings selected inside CV',
             'Full clouds (OT) · settings selected inside CV', 'Original Euclidean · centroids',
             'Original Euclidean · OT', 'Centered Euclidean · centroids', 'Centered Euclidean · OT',
             'Original cosine · centroids', 'Original cosine · OT',
             'Centered cosine · centroids', 'Centered cosine · OT']
    fig, ax = plt.subplots(figsize=(12, 7.5), constrained_layout=True)
    for i, name in enumerate(order):
        row = summary.loc[name]
        color = '#7c3ca6' if name.startswith('ot') else '#287c9b' if name == 'linear_outcome' else '#888888'
        ax.plot([row.auc_min, row.auc_max], [i, i], color=color, alpha=.4, lw=3)
        ax.scatter(row.auc_mean, i, c=color, s=65, zorder=3)
        ax.text(row.auc_max + .012, i, f'{row.auc_mean:.3f}', va='center', fontsize=10)
    ax.axvline(.5, ls='--', color='#888', lw=1)
    ax.set(yticks=range(len(order)), yticklabels=names, xlabel='Held-out-neuron ROC AUC', xlim=(.3, .95))
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    fig.suptitle('December 10 · Does trial-cloud transport improve D1/D2 decoding?\nCP · 39 D1 neurons · 34 D2 neurons', fontsize=16)
    fig.supxlabel('Dots: mean across 10 fold assignments · Bars: minimum–maximum, not confidence intervals\nSame 5 outer / 3 inner folds · Four conditions weighted equally · Non-repulsion representation', fontsize=10)
    fig.savefig(output / 'transport_decoding.png', dpi=int(cfg.dpi))
    plt.close(fig)
    wide = scores.pivot(index='repeat', columns='method', values='auc')
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for _, row in wide.iterrows():
        ax.plot([0, 1, 2], row[['linear_outcome', 'centroid_selected', 'ot_selected']], c='#b5b5b5', alpha=.6, marker='o', ms=3)
    mean = wide[['linear_outcome', 'centroid_selected', 'ot_selected']].mean()
    ax.plot([0, 1, 2], mean, c='#7c3ca6', lw=3, marker='o', ms=8)
    for i, value in enumerate(mean):
        ax.text(i, value + .025, f'{value:.3f}', ha='center', color='#7c3ca6')
    ax.axhline(.5, ls='--', color='#888', lw=1)
    ax.set(xticks=[0, 1, 2], xticklabels=['Outcome mean\nLinear probe', 'Condition centroids\nNearest neighbors', 'Full clouds · OT\nNearest neighbors'],
           ylabel='Held-out-neuron ROC AUC', ylim=(.3, .95), title='December 10 · Matched-fold comparison')
    ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Gray: each of 10 fold assignments · Purple: mean\nAll distance settings selected using training folds only', fontsize=10)
    fig.savefig(output / 'matched_fold_comparison.png', dpi=int(cfg.dpi))
    plt.close(fig)


def run(cfg):
    output = Path(cfg.output)
    (output / 'cache').mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(int(cfg.cpu_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    clouds, outcome, metadata, fingerprint = extract_clouds(Path(cfg.source), cfg)
    metadata.to_csv(output / 'neurons.csv', index=False)
    pd.DataFrame(dict(condition=CONDITIONS, trials=[x.shape[1] for x in clouds])).to_csv(output / 'trial_counts.csv', index=False)
    distances, descriptions = build_distances(clouds, fingerprint, cfg, output)
    summary, scores = evaluate(distances, descriptions, outcome, metadata, cfg, output)
    plot_results(summary, scores, output, cfg)
    print(f'Results: {output.resolve()}', flush=True)
