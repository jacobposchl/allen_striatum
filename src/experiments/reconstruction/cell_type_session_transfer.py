"""Label-blind neuron adaptation followed by a fixed source-session linear probe."""
from itertools import combinations
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def fit_source(cfg):
    """Select regularization using December 10 only, then freeze the full-data fit."""
    source, output = Path(cfg.source_decoding), Path(cfg.output)
    if not Path(cfg.target_model).exists():
        raise ValueError('Start target adaptation before creating its analysis subdirectory.')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'source_classifier.joblib').exists():
        raise FileExistsError('Source classifier already frozen; do not overwrite it after target evaluation.')
    OmegaConf.save(cfg, output / 'config.yaml')
    metadata = pd.read_csv(source / 'neurons.csv')
    keep = metadata.ccf_acronym.eq('CP').to_numpy()
    with np.load(source / 'cache/features.npz') as saved:
        contrasts = saved['joint_contrasts'][keep]
    width = contrasts.shape[1] // 3
    matrix = contrasts[:, width:2 * width].astype(float)
    labels = metadata.loc[keep, 'label'].eq('D2').to_numpy(dtype=int)
    folds = list(StratifiedKFold(int(cfg.source_folds), shuffle=True, random_state=int(cfg.seed)).split(matrix, labels))
    rows = []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for strength in cfg.regularization:
            for fold, (train, test) in enumerate(folds):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=float(strength), solver='liblinear',
                    class_weight='balanced', max_iter=2000, random_state=int(cfg.seed)))
                model.fit(matrix[train], labels[train])
                rows.append(dict(C=float(strength), fold=fold, auc=roc_auc_score(labels[test], model.predict_proba(matrix[test])[:, 1])))
        scores = pd.DataFrame(rows)
        means = scores.groupby('C').auc.mean().reindex(list(cfg.regularization))
        chosen = float(means.idxmax())
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=chosen, solver='liblinear',
            class_weight='balanced', max_iter=2000, random_state=int(cfg.seed)))
        classifier.fit(matrix, labels)
    scores.to_csv(output / 'source_regularization_cv.csv', index=False)
    package = dict(classifier=classifier, feature='outcome=.5*(left_reward+right_reward-left_omission-right_omission)',
                   source_units=metadata.loc[keep, 'id'].astype(int).tolist(), C=chosen,
                   source_model=str(cfg.source_model), source_features=matrix, source_labels=labels)
    joblib.dump(package, output / 'source_classifier.joblib')
    print(f'Frozen December 10 classifier: {len(labels)} CP neurons, C={chosen:g}, 256 outcome features.', flush=True)
    print('Source-only regularization CV (selection scores, not an unbiased accuracy estimate):\n' + means.to_string(), flush=True)


def exact_null(probability, labels):
    """Enumerate all positions of the three target D1 labels; do not refit or flip scores."""
    n1 = int((labels == 0).sum())
    n2 = len(labels) - n1
    if n1 != 3 or len(labels) != 30:
        raise ValueError('Exact target null expects the audited 3 D1 / 27 D2 cohort.')
    ranks = rankdata(probability)
    predicted_d1 = probability < .5
    rows = []
    for d1 in combinations(range(len(labels)), n1):
        ids = np.array(d1)
        auc = 1 - (ranks[ids].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
        correct_d1 = int(predicted_d1[ids].sum())
        correct_d2 = int((~predicted_d1).sum()) - (n1 - correct_d1)
        rows.append((auc, .5 * (correct_d1 / n1 + correct_d2 / n2)))
    return np.array(rows)


def plot_transfer(table, summary, null, output, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    primary = table[table.trial_subset == 'all']
    metric = summary[summary.trial_subset == 'all'].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), constrained_layout=True)
    for i, (label, color) in enumerate([('D1', '#8638a6'), ('D2', '#138a4c')]):
        rows = primary[primary.label == label].sort_values('probability_d2')
        jitter = np.linspace(-.13, .13, len(rows))
        axes[0].scatter(i + jitter, rows.probability_d2, color=color, s=55, alpha=.85)
        if label == 'D1':
            for x, row in zip(i + jitter, rows.itertuples()):
                axes[0].annotate(f' {row.unit_id}', (x, row.probability_d2), xytext=(5, 0), textcoords='offset points', fontsize=9)
    axes[0].axhline(.5, color='#777', ls='--')
    axes[0].set(xticks=[0, 1], xticklabels=['D1 (3 neurons)', 'D2 (27 neurons)'], ylim=(-.04, 1.04),
                ylabel='Fixed December 10 classifier · D2 score', title='March 31 neurons')
    cm = confusion_matrix(primary.label.eq('D2'), primary.probability_d2 >= .5, labels=[False, True])
    fraction = cm / cm.sum(axis=1, keepdims=True)
    axes[1].imshow(fraction, vmin=0, vmax=1, cmap='Blues')
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f'{cm[i,j]}\n{fraction[i,j]:.0%}', ha='center', va='center', fontsize=15,
                          color='white' if fraction[i,j] > .6 else 'black')
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'],
                xlabel='Predicted type', ylabel='Recorded type', title=f'Balanced accuracy: {metric.balanced_accuracy:.1%}')
    axes[2].hist(null[:, 0], bins=np.linspace(0, 1, 28), color='#cccccc', edgecolor='white')
    axes[2].axvline(metric.auc, color='#2878a1', lw=2)
    axes[2].set(xlabel='ROC AUC', ylabel='Label assignments', xlim=(0, 1),
                title=f'Transfer AUC: {metric.auc:.3f}\nExact one-sided p = {metric.p_exact_auc:.3f}')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 → March 31 · D1/D2 transfer\nShared reconstruction weights, classifier, scaling, and threshold fixed', fontsize=15)
    fig.savefig(output / 'cell_type_transfer.png', dpi=dpi)
    plt.close(fig)


def evaluate_transfer(cfg):
    import torch
    from src.common.checkpoints import load_checkpoint
    from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features

    torch.set_num_threads(int(cfg.cpu_threads))
    target, output = Path(cfg.target_model), Path(cfg.output)
    package = joblib.load(output / 'source_classifier.joblib')
    if package['source_model'] != str(cfg.source_model):
        raise ValueError('Classifier source model differs from the requested frozen model.')
    classifier = package['classifier']
    reference = load_checkpoint(Path(cfg.source_model) / 'checkpoint_best.pt')
    checkpoint = load_checkpoint(target / 'checkpoint_best.pt')
    final = load_checkpoint(target / 'checkpoint.pt')
    if final['epoch'] != final['config']['epochs']:
        raise ValueError('Wait for the predeclared adaptation run to finish before reading target labels.')
    for name, value in checkpoint['model'].items():
        if name != 'neuron_codes.weight':
            np.testing.assert_array_equal(value.cpu().numpy(), reference['model'][name].cpu().numpy())
    print('Verified every shared parameter is exactly unchanged.', flush=True)
    history = pd.read_csv(target / 'training_history.csv')
    best = history.loc[history.validation_diagnostic_mse.idxmin()]
    if checkpoint['epoch'] != int(best.epoch):
        raise ValueError('Checkpoint was not selected by minimum reconstruction validation error.')
    directory = target / 'recordings' / checkpoint['recording']
    trials = pd.read_csv(directory / 'trials.csv')
    units = pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(target, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, cfg)
    # Extract task features before consulting target cell-type labels.
    feature_sets = {}
    condition_order = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    for name, subset in [('all', np.ones(len(trials), dtype=bool)), ('validation', trials.split.eq('validation').to_numpy())]:
        masks = [subset & trials.condition.eq(c).to_numpy() for c in condition_order]
        if any(not mask.any() for mask in masks):
            raise ValueError('Every evaluated trial subset must contain all four conditions.')
        lr, rr, lo, ro = [joint[mask].mean(0) for mask in masks]
        feature_sets[name] = (.5 * (lr + rr - lo - ro)).astype(float)
    scaler = classifier.named_steps['standardscaler']
    rows, summaries, null_rows = [], [], []
    primary_null = None
    keep = units.ccf_acronym.eq('CP') & units.label.isin(['D1', 'D2'])
    labeled = units.loc[keep].reset_index(drop=True)
    labels = labeled.label.eq('D2').to_numpy(dtype=int)
    for name, matrix in feature_sets.items():
        all_probability = classifier.predict_proba(matrix)[:, 1]
        z_rms = np.sqrt(np.mean(scaler.transform(matrix) ** 2, axis=1))
        probability = all_probability[keep.to_numpy()]
        auc = roc_auc_score(labels, probability)
        null = exact_null(probability, labels)
        if name == 'all':
            primary_null = null
        balanced = balanced_accuracy_score(labels, probability >= .5)
        cm = confusion_matrix(labels, probability >= .5, labels=[0, 1])
        summaries.append(dict(trial_subset=name, neurons=len(labels), d1=int((labels == 0).sum()), d2=int(labels.sum()),
            auc=auc, balanced_accuracy=balanced, d1_recall=cm[0, 0] / cm[0].sum(), d2_recall=cm[1, 1] / cm[1].sum(),
            p_exact_auc=float(np.mean(null[:, 0] >= auc - 1e-12)),
            p_exact_two_sided_auc=float(np.mean(np.abs(null[:, 0] - .5) >= abs(auc - .5) - 1e-12)),
            p_exact_balanced_accuracy=float(np.mean(null[:, 1] >= balanced - 1e-12)),
            adaptation_epoch=checkpoint['epoch'], reconstruction_validation_mse=float(best.validation_diagnostic_mse)))
        selected_rms = z_rms[keep.to_numpy()]
        for i, row in enumerate(labeled.itertuples()):
            rows.append(dict(trial_subset=name, unit_id=int(row.id), label=row.label, probability_d2=float(probability[i]),
                predicted_label='D2' if probability[i] >= .5 else 'D1', source_standardized_rms=float(selected_rms[i])))
        null_rows.extend(dict(trial_subset=name, assignment=i, auc=a, balanced_accuracy=b) for i, (a, b) in enumerate(null))
        if name == 'all':
            pd.DataFrame(dict(unit_id=units.id, region=units.ccf_acronym, probability_d2=all_probability,
                              source_standardized_rms=z_rms)).to_csv(output / 'all_unit_predictions.csv', index=False)
            source_rms = np.sqrt(np.mean(scaler.transform(package['source_features']) ** 2, axis=1))
            groups = {'December 10 labeled CP': source_rms,
                      'March 31 labeled CP': selected_rms,
                      'March 31 all CP': z_rms[units.ccf_acronym.eq('CP').to_numpy()]}
            pd.DataFrame([dict(group=group, neurons=len(values), median_rms=np.median(values),
                minimum_rms=values.min(), maximum_rms=values.max()) for group, values in groups.items()]).to_csv(
                    output / 'feature_shift.csv', index=False)
    table, summary = pd.DataFrame(rows), pd.DataFrame(summaries)
    table.to_csv(output / 'labeled_neuron_predictions.csv', index=False)
    summary.to_csv(output / 'transfer_metrics.csv', index=False)
    pd.DataFrame(null_rows).to_csv(output / 'exact_label_null.csv', index=False)
    pd.DataFrame(dict(epoch=history.epoch, train_mse=history.diagnostic_mse,
                     validation_mse=history.validation_diagnostic_mse)).to_csv(output / 'adaptation_loss.csv', index=False)
    plot_transfer(table, summary, primary_null, output, int(cfg.dpi))
    print(summary.to_string(index=False), flush=True)
    print('D1 neurons:\n' + table[(table.label == 'D1') & (table.trial_subset == 'all')].to_string(index=False), flush=True)
    print(f'Figure: {(output / "cell_type_transfer.png").resolve()}', flush=True)
