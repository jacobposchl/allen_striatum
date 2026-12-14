"""Decompose CP D1/D2 decoding with matched neuron folds and observed curves."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from omegaconf import OmegaConf
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.experiments.reconstruction.cell_type_decoding import nested_predict, permutation_run


CONTRASTS = ['choice', 'outcome', 'interaction']
CONTRAST_LABELS = ['Left − right', 'Reward − omission', 'Choice × outcome']
REPRESENTATIONS = {'joint': 'Joint representation', 'observed': 'Observed curves',
                   'shape': 'Observed shapes only', 'reconstructed': 'Reconstructed curves'}


def contrasts(curves):
    left_reward, right_reward, left_omission, right_omission = curves.transpose(1, 0, 2)
    return dict(choice=.5 * (left_reward + left_omission - right_reward - right_omission),
                outcome=.5 * (left_reward + right_reward - left_omission - right_omission),
                interaction=(left_reward - left_omission) - (right_reward - right_omission))


def load_features(source):
    metadata = pd.read_csv(source / 'neurons.csv')
    cp = metadata.ccf_acronym.eq('CP').to_numpy()
    with np.load(source / 'cache/features.npz') as saved:
        curves = {name: saved[key][cp].reshape(cp.sum(), 4, -1).astype(float)
                  for name, key in [('joint', 'joint_conditions'), ('observed', 'observed_curves'),
                                    ('shape', 'observed_shapes'), ('reconstructed', 'reconstructed_curves')]}
        previous = saved['joint_contrasts'][cp].astype(float)
    features = {}
    for representation, values in curves.items():
        components = contrasts(values)
        features.update({f'{representation}_{name}': x for name, x in components.items()})
        features[f'{representation}_all'] = np.concatenate(list(components.values()), axis=1)
        if representation == 'joint':
            # Use the exact saved float32 arithmetic for matching the preceding analysis.
            features['joint_all'] = previous
            width = curves['joint'].shape[-1]
            for i, name in enumerate(CONTRASTS):
                features[f'joint_{name}'] = previous[:, i * width:(i + 1) * width]
            for name in CONTRASTS:
                features[f'joint_without_{name}'] = np.concatenate(
                    [features[f'joint_{other}'] for other in CONTRASTS if other != name], axis=1)
    if any(not np.isfinite(x).all() for x in features.values()):
        raise ValueError('Nonfinite CP features.')
    return features, curves, metadata.loc[cp].reset_index(drop=True)


def plot_decoding(summary, repeats, output, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True,
                             gridspec_kw={'width_ratios': [1.25, 1]})
    colors = ['#2878a1', '#c17c32', '#379367', '#9461ad']
    for offset, (representation, label), color in zip(np.linspace(-.27, .27, 4), REPRESENTATIONS.items(), colors):
        for i, contrast in enumerate(CONTRASTS):
            row = summary.loc[f'{representation}_{contrast}']
            axes[0].plot([row.auc_min, row.auc_max], [i + offset] * 2, color=color, lw=2, alpha=.5)
            axes[0].scatter(row.auc_mean, i + offset, color=color, s=55, label=label if i == 0 else None)
    axes[0].set(yticks=range(3), yticklabels=CONTRAST_LABELS, title='Each contrast by itself', ylim=(3.25, -.65))
    axes[0].legend(loc='lower left', fontsize=9, frameon=False)
    ablations = ['joint_all'] + [f'joint_without_{name}' for name in CONTRASTS]
    for i, key in enumerate(ablations):
        row = summary.loc[key]
        axes[1].plot([row.auc_min, row.auc_max], [i, i], color='#b6cbd5', lw=4)
        axes[1].scatter(row.auc_mean, i, c='#2878a1', s=65)
        axes[1].annotate(f'{row.auc_mean:.2f}', (row.auc_mean, i), xytext=(4, 9), textcoords='offset points')
    axes[1].set(yticks=range(4), yticklabels=['All three', 'Without choice', 'Without outcome', 'Without interaction'],
                title='Joint features: remove one contrast', ylim=(3.5, -.6))
    for ax in axes:
        ax.axvline(.5, color='#777', ls='--', lw=1)
        ax.set(xlim=(.25, .9), xlabel='Held-out-neuron ROC AUC')
        ax.grid(axis='x', alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · What carries CP D1/D2 information?\n39 D1 neurons · 34 D2 neurons', fontsize=17)
    fig.supxlabel('Dots: mean across 10 neuron-fold assignments · Lines: minimum–maximum across assignments (not confidence intervals)', fontsize=10)
    fig.savefig(output / 'contrast_decoding.png', dpi=dpi)
    plt.close(fig)


def plot_response_curves(curves, metadata, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(int(cfg.seed))
    time = -.5 + .1 * (np.arange(35) + .5)
    colors = {'D1': '#8638a6', 'D2': '#138a4c'}
    resamples = {label: rng.integers(0, (metadata.label == label).sum(),
                 (int(cfg.bootstrap_samples), (metadata.label == label).sum())) for label in colors}
    records = []

    def draw(ax, values, name, representation):
        for label, color in colors.items():
            group = values[metadata.label.eq(label).to_numpy()]
            mean = group.mean(0)
            boot = group[resamples[label]].mean(1)
            low, high = np.quantile(boot, [.025, .975], axis=0)
            ax.fill_between(time, low, high, color=color, alpha=.15)
            ax.plot(time, mean, color=color, lw=2, label=f'{label} (n={len(group)})')
            records.extend(dict(representation=representation, curve=name, label=label, time_s=t,
                                mean=m, lower=l, upper=h) for t, m, l, h in zip(time, mean, low, high))
        ax.axvline(0, color='#777', lw=1, ls='--')
        ax.axhline(0, color='#aaa', lw=.7)
        ax.set(xlim=(-.5, 3), xticks=[-.5, 0, 1, 2, 3])
        ax.spines[['top', 'right']].set_visible(False)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
    for row, representation in enumerate(['observed', 'shape']):
        components = contrasts(curves[representation])
        for col, (name, title) in enumerate(zip(CONTRASTS, CONTRAST_LABELS)):
            draw(axes[row, col], components[name], name, representation)
            axes[row, col].set_title(title)
        axes[row, 0].set_ylabel('Baseline-relative firing / neuron scale' if row == 0 else 'Within-curve standardized response')
    axes[0, 0].legend(frameon=False)
    fig.suptitle('CP · Observed response differences in D1 and D2 neurons', fontsize=17)
    fig.supxlabel('Time from lick-bout onset (s) · Shading: pointwise 95% neuron-bootstrap intervals', fontsize=11)
    fig.savefig(output / 'observed_contrast_curves.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, constrained_layout=True)
    for ax, index, name in zip(axes.ravel(), [0, 1, 2, 3], ['Left · Reward', 'Right · Reward', 'Left · Omission', 'Right · Omission']):
        draw(ax, curves['observed'][:, index], name, 'observed')
        ax.set_title(name)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('CP · Observed condition-average responses', fontsize=17)
    fig.supylabel('Baseline-relative firing / neuron scale')
    fig.supxlabel('Time from lick-bout onset (s) · Shading: pointwise 95% neuron-bootstrap intervals', fontsize=11)
    fig.savefig(output / 'observed_condition_curves.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True, constrained_layout=True)
    for ax, representation in zip(axes, ['observed', 'reconstructed']):
        draw(ax, contrasts(curves[representation])['outcome'], 'outcome_focus', representation)
        ax.set_title(f'{representation.capitalize()} · Reward − omission')
    axes[0].legend(frameon=False)
    axes[0].set_ylabel('Baseline-relative firing / neuron scale')
    fig.suptitle('CP · Outcome-related response changes', fontsize=16)
    fig.supxlabel('Time from lick-bout onset (s) · Shading: pointwise 95% neuron-bootstrap intervals', fontsize=10)
    fig.savefig(output / 'outcome_response_curves.png', dpi=int(cfg.dpi))
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / 'response_curve_summary.csv', index=False)

    windows = [('prebout', -.5, 0), ('early', 0, .5), ('middle', .5, 1.5), ('late', 1.5, 3)]
    window_rows = []
    for representation in ['observed', 'shape']:
        for name, values in contrasts(curves[representation]).items():
            for window, start, stop in windows:
                scalar = values[:, (time >= start) & (time < stop)].mean(1)
                for i, value in enumerate(scalar):
                    window_rows.append(dict(unit_id=int(metadata.iloc[i].id), label=metadata.iloc[i].label,
                        representation=representation, contrast=name, window=window, value=value))
    pd.DataFrame(window_rows).to_csv(output / 'neuron_window_contrasts.csv', index=False)


def check_decoder_subspaces(features, metadata, cfg, output):
    """Locate outcome information in directions read or ignored by the final layer."""
    from src.common.checkpoints import load_checkpoint
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    checkpoint = load_checkpoint(Path(cfg.source).parent / 'checkpoint_best.pt')
    weight = checkpoint['model']['decoder.4.weight'].cpu().numpy().astype(float)
    _, singular, right = np.linalg.svd(weight, full_matrices=False)
    rank = int((singular > singular.max() * max(weight.shape) * np.finfo(float).eps).sum())
    basis = right[:rank]
    outcome = features['joint_outcome']
    read = (outcome @ basis.T) @ basis
    ignored = outcome - read
    np.testing.assert_allclose(read @ weight.T, outcome @ weight.T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ignored @ weight.T, 0, atol=1e-10)
    matrices = dict(full=outcome, read_by_output=read, ignored_by_output=ignored)
    labels = metadata.label.eq('D2').to_numpy(dtype=int)
    regions = metadata.ccf_acronym.to_numpy()
    rows = []
    for repeat in range(int(cfg.split_repeats)):
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            predictions, _, _ = nested_predict(matrices, labels, regions, cfg, int(cfg.seed) + repeat)
        rows.extend(dict(repeat=repeat, subspace=name, auc=roc_auc_score(labels, p)) for name, p in predictions.items())
    scores = pd.DataFrame(rows)
    scores.to_csv(output / 'decoder_subspace_scores.csv', index=False)
    summary = scores.groupby('subspace').auc.agg(['mean', 'min', 'max'])
    summary['rank'] = pd.Series(dict(full=weight.shape[1], read_by_output=rank, ignored_by_output=weight.shape[1] - rank))
    summary.to_csv(output / 'decoder_subspace_summary.csv')
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    keys = ['full', 'read_by_output', 'ignored_by_output']
    for i, key in enumerate(keys):
        row = summary.loc[key]
        ax.plot([row['min'], row['max']], [i, i], color='#b6cbd5', lw=4)
        ax.scatter(row['mean'], i, s=70, color='#2878a1')
        ax.annotate(f'{row["mean"]:.2f}', (row['mean'], i), xytext=(4, 9), textcoords='offset points')
    ax.set(yticks=range(3), yticklabels=['Full outcome contrast', f'Directions read by output ({rank}D)',
                                       f'Directions ignored by output ({weight.shape[1] - rank}D)'],
           xlim=(.3, .95), ylim=(2.5, -.6), xlabel='Held-out-neuron ROC AUC')
    ax.axvline(.5, color='#777', ls='--', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('CP · Where does the outcome-related D1/D2 information reside?', fontsize=14)
    fig.supxlabel('Mean and range across 10 neuron-fold assignments · Exploratory subspace diagnostic', fontsize=10)
    fig.savefig(output / 'decoder_subspaces.png', dpi=int(cfg.dpi))
    plt.close(fig)
    print('Decoder subspaces:\n' + summary.to_string(), flush=True)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    features, curves, metadata = load_features(source)
    metadata.to_csv(output / 'neurons.csv', index=False)
    labels = metadata.label.eq('D2').to_numpy(dtype=int)
    regions = metadata.ccf_acronym.to_numpy()
    repetitions, predictions, selected_regularization = [], [], []
    for repeat in range(int(cfg.split_repeats)):
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            probabilities, folds, choices = nested_predict(features, labels, regions, cfg, int(cfg.seed) + repeat)
        selected_regularization.extend(dict(repeat=repeat, **row) for row in choices)
        for name, probability in probabilities.items():
            repetitions.append(dict(repeat=repeat, feature=name, auc=roc_auc_score(labels, probability),
                balanced_accuracy=balanced_accuracy_score(labels, probability >= .5)))
            predictions.extend(dict(repeat=repeat, feature=name, unit_id=int(metadata.iloc[i].id),
                true_d2=int(labels[i]), probability_d2=float(p), fold=int(folds[i])) for i, p in enumerate(probability))
        print(f'Neuron-fold assignment {repeat + 1}/{cfg.split_repeats} complete.', flush=True)
    repeats = pd.DataFrame(repetitions)
    repeats.to_csv(output / 'split_scores.csv', index=False)
    pd.DataFrame(predictions).to_csv(output / 'neuron_predictions.csv', index=False)
    pd.DataFrame(selected_regularization).to_csv(output / 'selected_regularization.csv', index=False)
    summary = repeats.groupby('feature').agg(auc_mean=('auc', 'mean'), auc_min=('auc', 'min'),
        auc_max=('auc', 'max'), balanced_accuracy_mean=('balanced_accuracy', 'mean'))
    primary = repeats[repeats.repeat == 0].set_index('feature')
    summary['auc_primary'] = primary.auc
    summary['balanced_accuracy_primary'] = primary.balanced_accuracy
    summary.to_csv(output / 'summary.csv')
    print(summary.to_string(), flush=True)
    # This is a decomposition of the same decoder, not a new independently selected model.
    previous = pd.read_csv(source / 'split_sensitivity.csv')
    previous = previous[(previous.scope == 'CP') & (previous.feature == 'joint_contrasts')].sort_values('repeat')
    np.testing.assert_allclose(repeats[repeats.feature == 'joint_all'].sort_values('repeat').auc,
                               previous.auc, atol=1e-12)
    plot_decoding(summary, repeats, output, int(cfg.dpi))
    plot_response_curves(curves, metadata, cfg, output)
    null_rows = []
    with parallel_config(backend='loky', n_jobs=int(cfg.jobs), inner_max_num_threads=1):
        tasks = Parallel(return_as='generator')(delayed(permutation_run)(i, features, labels, regions, cfg)
                                                for i in range(int(cfg.permutations)))
        for index, rows in enumerate(tasks):
            null_rows.extend(rows)
            if (index + 1) % 25 == 0 or index + 1 == int(cfg.permutations):
                print(f'Nested label permutations: {index + 1}/{cfg.permutations}.', flush=True)
    null = pd.DataFrame(null_rows)
    null.to_csv(output / 'permutation_scores.csv', index=False)
    maximum = null.groupby('permutation').auc.max().to_numpy()
    for name in summary.index:
        auc = summary.loc[name, 'auc_primary']
        distribution = null.loc[null.feature == name, 'auc'].to_numpy()
        summary.loc[name, 'p_permutation'] = (1 + (distribution >= auc).sum()) / (len(distribution) + 1)
        summary.loc[name, 'p_familywise_19'] = (1 + (maximum >= auc).sum()) / (len(maximum) + 1)
    summary.to_csv(output / 'summary.csv')
    paired = repeats.pivot(index='repeat', columns='feature', values='auc')
    pd.DataFrame([dict(removed=name, mean_auc_change_after_removal=(paired[f'joint_without_{name}'] - paired.joint_all).mean(),
                       min_auc_change=(paired[f'joint_without_{name}'] - paired.joint_all).min(),
                       max_auc_change=(paired[f'joint_without_{name}'] - paired.joint_all).max()) for name in CONTRASTS]).to_csv(output / 'ablation_changes.csv', index=False)
    print(summary.to_string(), flush=True)
    check_decoder_subspaces(features, metadata, cfg, output)
    print(f'Figures: {output.resolve()}', flush=True)
