"""Neuron-held-out, nested linear probes of fixed response representations."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from omegaconf import OmegaConf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


FEATURE_NAMES = {
    'rate': 'Firing rate',
    'anatomy': 'Anatomy',
    'rate_anatomy': 'Firing rate + anatomy',
    'static': 'Static latent',
    'joint_conditions': 'Joint: four conditions',
    'joint_contrasts': 'Joint: task contrasts',
    'observed_curves': 'Observed response curves',
    'observed_shapes': 'Observed shapes only',
    'reconstructed_curves': 'Reconstructed response curves',
}


def extract_features(source, output, cfg):
    import torch
    from src.common.checkpoints import load_checkpoint
    from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
    from src.experiments.reconstruction.pooled_data import CONDITIONS

    torch.set_num_threads(4)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    selected = units.label.isin(['D1', 'D2']).to_numpy()
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, reconstructed = decoder_features(checkpoint, identity, states, cfg)
    data_cfg = checkpoint['config']['data']
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'][:, selected].astype(float)
        baseline = data['baseline_hz'][:, selected]
        scale = data['scale_hz'][selected]
    factor = round(data_cfg['response_bin_s'] / data_cfg['bin_size_s'])
    rates = counts.reshape(len(trials), selected.sum(), -1, factor).sum(-1) / data_cfg['response_bin_s']
    observed = (rates - baseline[..., None]) / scale[None, :, None]
    joint, reconstructed = joint[:, selected], reconstructed[:, selected]
    masks = [trials.condition.eq(c).to_numpy() for c in CONDITIONS]
    if not all(mask.any() for mask in masks):
        raise ValueError('All four trial conditions are required.')
    condition_joint = np.stack([joint[m].mean(0) for m in masks], axis=1)
    condition_observed = np.stack([observed[m].mean(0) for m in masks], axis=1)
    condition_reconstructed = np.stack([reconstructed[m].mean(0) for m in masks], axis=1)
    # Condition order: left reward, right reward, left omission, right omission.
    lr, rr, lo, ro = condition_joint.transpose(1, 0, 2)
    contrasts = np.concatenate([.5 * (lr + lo - rr - ro),
                                .5 * (lr + rr - lo - ro),
                                (lr - lo) - (rr - ro)], axis=1)
    centered = condition_observed - condition_observed.mean(-1, keepdims=True)
    shape = centered / np.maximum(centered.std(-1, keepdims=True), 1e-8)
    metadata = units.loc[selected, ['id', 'label', 'ccf_acronym', 'label_source', 'firing_rate']].reset_index(drop=True)
    metadata['mean_trial_rate_hz'] = rates.mean(axis=(0, 2))
    metadata['mean_baseline_rate_hz'] = baseline.mean(0)
    rate_features = np.log1p(metadata[['firing_rate', 'mean_trial_rate_hz', 'mean_baseline_rate_hz']].to_numpy())
    anatomy = metadata.ccf_acronym.eq('CP').to_numpy(dtype=float)[:, None]
    n = len(metadata)
    features = dict(rate=rate_features, anatomy=anatomy,
                    rate_anatomy=np.column_stack([rate_features, anatomy]),
                    static=identity[selected], joint_conditions=condition_joint.reshape(n, -1),
                    joint_contrasts=contrasts, observed_curves=condition_observed.reshape(n, -1),
                    observed_shapes=shape.reshape(n, -1),
                    reconstructed_curves=condition_reconstructed.reshape(n, -1))
    for name, values in features.items():
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite values in {name}.')
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / 'features.npz', **features)
    metadata.to_csv(output / 'neurons.csv', index=False)
    pd.DataFrame({'condition': CONDITIONS, 'trial_count': [m.sum() for m in masks]}).to_csv(output / 'trial_counts.csv', index=False)
    print(f'Loaded epoch {checkpoint["epoch"]}: {n} labeled neurons; {len(trials)} trials.', flush=True)
    return features, metadata


def nested_predict(features, labels, regions, cfg, seed):
    """One prediction per neuron; all feature sets use identical nested folds."""
    strata = np.array([f'{r}_{y}' for r, y in zip(regions, labels)])
    outer = StratifiedKFold(int(cfg.outer_folds), shuffle=True, random_state=seed)
    predictions = {name: np.full(len(labels), np.nan) for name in features}
    folds = np.full(len(labels), -1)
    choices = []
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(labels)), strata)):
        folds[test] = fold
        inner = StratifiedKFold(int(cfg.inner_folds), shuffle=True, random_state=seed + fold + 1)
        inner_splits = list(inner.split(np.zeros(len(train)), strata[train]))
        for name, matrix in features.items():
            scores = np.zeros(len(cfg.regularization))
            for inner_train, inner_test in inner_splits:
                scaler = StandardScaler().fit(matrix[train[inner_train]])
                fit_x = scaler.transform(matrix[train[inner_train]])
                test_x = scaler.transform(matrix[train[inner_test]])
                for j, strength in enumerate(cfg.regularization):
                    model = LogisticRegression(C=float(strength), solver='liblinear',
                        class_weight='balanced', max_iter=2000, random_state=seed)
                    model.fit(fit_x, labels[train[inner_train]])
                    probability = model.predict_proba(test_x)[:, 1]
                    scores[j] += roc_auc_score(labels[train[inner_test]], probability)
            best = int(np.argmax(scores))
            scaler = StandardScaler().fit(matrix[train])
            model = LogisticRegression(C=float(cfg.regularization[best]), solver='liblinear',
                class_weight='balanced', max_iter=2000, random_state=seed)
            model.fit(scaler.transform(matrix[train]), labels[train])
            predictions[name][test] = model.predict_proba(scaler.transform(matrix[test]))[:, 1]
            choices.append(dict(feature=name, fold=fold, C=float(cfg.regularization[best])))
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Incomplete held-out predictions.')
    return predictions, folds, choices


def permutation_run(index, features, labels, regions, cfg):
    seed = int(cfg.seed) + 10000 + index
    rng = np.random.default_rng(seed)
    permuted = labels.copy()
    for region in np.unique(regions):
        rows = np.flatnonzero(regions == region)
        permuted[rows] = rng.permutation(permuted[rows])
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        predictions, _, _ = nested_predict(features, permuted, regions, cfg, seed)
    return [dict(permutation=index, feature=name, auc=roc_auc_score(permuted, p),
                 balanced_accuracy=balanced_accuracy_score(permuted, p >= .5))
            for name, p in predictions.items()]


def repeat_splits(features, metadata, cfg, output):
    rows = []
    for scope in ['All', 'CP', 'ACB']:
        subset = np.ones(len(metadata), dtype=bool) if scope == 'All' else metadata.ccf_acronym.eq(scope).to_numpy()
        units = metadata.loc[subset].reset_index(drop=True)
        matrices = {name: np.asarray(x[subset], dtype=float) for name, x in features.items()}
        labels = units.label.eq('D2').to_numpy(dtype=int)
        regions = units.ccf_acronym.to_numpy()
        for repeat in range(int(cfg.split_repeats)):
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                predictions, _, _ = nested_predict(matrices, labels, regions, cfg, int(cfg.seed) + repeat)
            rows.extend(dict(scope=scope, repeat=repeat, feature=name, auc=roc_auc_score(labels, p),
                        balanced_accuracy=balanced_accuracy_score(labels, p >= .5))
                        for name, p in predictions.items())
        print(f'{scope}: completed {cfg.split_repeats} alternative fold assignments.', flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / 'split_sensitivity.csv', index=False)
    results.groupby(['scope', 'feature']).agg(auc_mean=('auc', 'mean'), auc_min=('auc', 'min'),
        auc_max=('auc', 'max'), balanced_accuracy_mean=('balanced_accuracy', 'mean')).to_csv(output / 'split_sensitivity_summary.csv')


def make_plots(summary, predictions, permutations, output, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    order = list(FEATURE_NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True, constrained_layout=True)
    for ax, scope in zip(axes, ['All', 'CP', 'ACB']):
        table = summary[summary.scope == scope].set_index('feature').loc[order]
        null = permutations[permutations.scope == scope]
        for i, name in enumerate(order):
            low, high = np.quantile(null.loc[null.feature == name, 'auc'], [.025, .975])
            ax.plot([low, high], [i, i], color='#dddddd', lw=12, solid_capstyle='round')
        colors = ['#a0a0a0'] * 3 + ['#3a7da5'] * 3 + ['#ba7541'] * 3
        ax.scatter(table.auc, np.arange(len(order)), c=colors, s=75, zorder=3)
        for i, row in enumerate(table.itertuples()):
            suffix = '*' if min(1, 3 * row.p_familywise) <= .05 else ''
            ax.annotate(f'{row.auc:.2f}{suffix}', (row.auc, i), xytext=(8, 7), textcoords='offset points', fontsize=10)
        ax.axvline(.5, color='#777777', ls='--', lw=1)
        ax.set(xlim=(0.2, 1), xlabel='Held-out-neuron ROC AUC',
               title=f'{scope if scope != "All" else "CP + ACB"} · {int(table.iloc[0].neurons)} neurons',
               yticks=np.arange(len(order)), yticklabels=[FEATURE_NAMES[n] for n in order])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.15)
    axes[0].invert_yaxis()
    fig.suptitle('December 10 · D1 versus D2 decoding\nFive-fold neuron-held-out classification · Non-repulsion model', fontsize=17)
    fig.supxlabel('Gray bars: central 95% of label-shuffled AUCs · * p ≤ 0.05 after correction across feature sets and region analyses', fontsize=11)
    fig.savefig(output / 'cell_type_decoding.png', dpi=dpi)
    plt.close(fig)

    pooled = predictions[predictions.scope == 'All']
    fig, axes = plt.subplots(3, 3, figsize=(11, 11), constrained_layout=True)
    for ax, name in zip(axes.ravel(), order):
        rows = pooled[pooled.feature == name]
        counts = confusion_matrix(rows.true_d2, rows.probability_d2 >= .5, labels=[0, 1])
        fractions = counts / counts.sum(axis=1, keepdims=True)
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{counts[i,j]}\n{fractions[i,j]:.0%}', ha='center', va='center',
                        color='white' if fractions[i,j] > .6 else 'black', fontsize=13)
        ax.set(title=FEATURE_NAMES[name], xticks=[0, 1], yticks=[0, 1], xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'])
    fig.supxlabel('Predicted cell type')
    fig.supylabel('Recorded cell type')
    fig.suptitle('December 10 · Held-out-neuron predictions\nCounts and percentage within recorded cell type', fontsize=16)
    fig.savefig(output / 'cell_type_confusion_matrices.png', dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4), constrained_layout=True)
    for ax, scope in zip(axes, ['All', 'CP', 'ACB']):
        rows = predictions[(predictions.scope == scope) & (predictions.feature == 'joint_contrasts')]
        counts = confusion_matrix(rows.true_d2, rows.probability_d2 >= .5, labels=[0, 1])
        fractions = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(fractions, vmin=0, vmax=1, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{counts[i,j]}\n{fractions[i,j]:.0%}', ha='center', va='center',
                        color='white' if fractions[i,j] > .6 else 'black', fontsize=14)
        ax.set(title=scope if scope != 'All' else 'CP + ACB', xticks=[0, 1], yticks=[0, 1],
               xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'])
    fig.supxlabel('Predicted cell type')
    fig.supylabel('Recorded cell type')
    fig.suptitle('Joint task contrasts · Held-out-neuron predictions', fontsize=15)
    fig.savefig(output / 'task_contrast_confusion_matrices.png', dpi=dpi)
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    features, metadata = extract_features(source, output, cfg)
    all_predictions, summaries, all_null, all_choices = [], [], [], []
    for scope in ['All', 'CP', 'ACB']:
        subset = np.ones(len(metadata), dtype=bool) if scope == 'All' else metadata.ccf_acronym.eq(scope).to_numpy()
        units = metadata.loc[subset].reset_index(drop=True)
        matrices = {name: np.asarray(x[subset], dtype=float) for name, x in features.items()}
        labels = units.label.eq('D2').to_numpy(dtype=int)
        regions = units.ccf_acronym.to_numpy()
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            probabilities, folds, choices = nested_predict(matrices, labels, regions, cfg, int(cfg.seed))
        print(f'{scope}: observed AUCs ' + ', '.join(f'{name}={roc_auc_score(labels,p):.3f}' for name,p in probabilities.items()), flush=True)
        all_choices.extend(dict(scope=scope, **row) for row in choices)
        for name, probability in probabilities.items():
            all_predictions.extend(dict(scope=scope, feature=name, unit_id=int(units.iloc[i].id),
                region=regions[i], true_d2=int(labels[i]), probability_d2=float(p), fold=int(folds[i]))
                for i, p in enumerate(probability))
        pd.DataFrame(all_predictions).to_csv(output / 'neuron_predictions.csv', index=False)
        n_permutations = int(cfg.permutations[scope])
        print(f'{scope}: running {n_permutations} within-region label permutations with nested refitting.', flush=True)
        with parallel_config(backend='loky', n_jobs=int(cfg.jobs), inner_max_num_threads=1):
            tasks = Parallel(return_as='generator')(delayed(permutation_run)(i, matrices, labels, regions, cfg)
                                                    for i in range(n_permutations))
            null_rows = []
            for index, rows in enumerate(tasks):
                null_rows.extend(dict(scope=scope, **row) for row in rows)
                if (index + 1) % 20 == 0 or index + 1 == n_permutations:
                    print(f'{scope}: {index + 1}/{n_permutations} permutations complete.', flush=True)
        null = pd.DataFrame(null_rows)
        all_null.extend(null_rows)
        maxima = null.groupby('permutation').auc.max().to_numpy()
        for name, probability in probabilities.items():
            auc = roc_auc_score(labels, probability)
            shuffled = null.loc[null.feature == name, 'auc'].to_numpy()
            summaries.append(dict(scope=scope, feature=name, dimensions=matrices[name].shape[1],
                neurons=len(units), d1=int((labels == 0).sum()), d2=int(labels.sum()), auc=auc,
                balanced_accuracy=balanced_accuracy_score(labels, probability >= .5),
                p_permutation=(1 + (shuffled >= auc).sum()) / (len(shuffled) + 1),
                p_familywise=(1 + (maxima >= auc).sum()) / (len(maxima) + 1)))
        pd.DataFrame(summaries).to_csv(output / 'summary.csv', index=False)
        pd.DataFrame(all_null).to_csv(output / 'permutation_scores.csv', index=False)
    pd.DataFrame(all_choices).to_csv(output / 'selected_regularization.csv', index=False)
    repeat_splits(features, metadata, cfg, output)
    summary = pd.DataFrame(summaries)
    summary['p_familywise_all_scopes'] = (3 * summary.p_familywise).clip(upper=1)
    summary.to_csv(output / 'summary.csv', index=False)
    make_plots(summary, pd.DataFrame(all_predictions), pd.DataFrame(all_null), output, int(cfg.dpi))
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(f'Figures: {output.resolve()}', flush=True)
