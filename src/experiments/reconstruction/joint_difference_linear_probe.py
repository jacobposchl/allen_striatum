"""Session-grouped cross-validation of a D1/D2 linear probe on joint differences."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def run(source):
    source = Path(source)/'joint_outcome_difference'
    frame = pd.read_csv(source/'joint_outcome_difference_coordinates.csv', dtype={'session': str, 'animal': str})
    with np.load(source/'joint_outcome_difference_latents.npz') as arrays:
        values = arrays['embeddings'].astype(np.float64)
        for field in ['session', 'unit_id']:
            np.testing.assert_array_equal(arrays[field], frame[field].to_numpy())
    selected = frame.cell_type.isin(['D1', 'D2']).to_numpy()
    frame = frame.loc[selected].reset_index(drop=True)
    values = values[selected]
    labels = frame.cell_type.eq('D1').to_numpy(dtype=int)
    if values.shape != (len(frame), 256) or not np.isfinite(values).all() or frame.duplicated(['session', 'unit_id']).any():
        raise ValueError('Expected unique tagged neurons with finite 256D difference vectors')
    output = source/'linear_probe'
    output.mkdir(exist_ok=False)
    probabilities = np.full(len(frame), np.nan)
    fold_ids = np.zeros(len(frame), dtype=int)
    metrics, curves = [], []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=17)
    for fold, (train, test) in enumerate(splitter.split(values, labels, frame.session), 1):
        train_sessions = set(frame.iloc[train].session)
        test_sessions = set(frame.iloc[test].session)
        if train_sessions & test_sessions or len(np.unique(labels[test])) != 2 or len(np.unique(labels[train])) != 2:
            raise ValueError('Each fold needs disjoint sessions and both classes')
        if np.isfinite(probabilities[test]).any():
            raise ValueError('A neuron appeared in more than one test fold')
        # Fixed regularization avoids choosing hyperparameters using held-out labels.
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, l1_ratio=0, class_weight='balanced', solver='lbfgs', max_iter=5000, random_state=17))
        model.fit(values[train], labels[train])
        scaler = model.named_steps['standardscaler']
        np.testing.assert_allclose(scaler.mean_, values[train].mean(0))
        probe = model.named_steps['logisticregression']
        if probe.n_iter_.max() >= probe.max_iter:
            raise RuntimeError('Linear probe did not converge')
        score = model.predict_proba(values[test])[:, 1]
        prediction = (score >= .5).astype(int)
        probabilities[test] = score
        fold_ids[test] = fold
        metrics.append(dict(fold=fold, train_units=len(train), test_units=len(test),
                            test_d1=int(labels[test].sum()), test_d2=int((labels[test] == 0).sum()),
                            test_sessions=';'.join(sorted(test_sessions)),
                            roc_auc=roc_auc_score(labels[test], score),
                            balanced_accuracy=balanced_accuracy_score(labels[test], prediction),
                            accuracy=accuracy_score(labels[test], prediction)))
        fpr, tpr, _ = roc_curve(labels[test], score)
        curves.append((fold, fpr, tpr, metrics[-1]['roc_auc']))
        print(f'Fold {fold}: {len(test)} held-out neurons; AUC={metrics[-1]["roc_auc"]:.3f}; '
              f'balanced accuracy={metrics[-1]["balanced_accuracy"]:.3f}', flush=True)
    if not np.isfinite(probabilities).all() or not (fold_ids > 0).all():
        raise ValueError('Every tagged neuron must receive exactly one held-out prediction')
    frame['fold'] = fold_ids
    frame['p_d1'] = probabilities
    frame['predicted_cell_type'] = np.where(probabilities >= .5, 'D1', 'D2')
    frame.to_csv(output/'held_out_predictions.csv', index=False)
    table = pd.DataFrame(metrics)
    table.to_csv(output/'fold_metrics.csv', index=False)
    summary = pd.DataFrame([
        dict(aggregation='equal_weight_fold_mean', roc_auc=table.roc_auc.mean(),
             balanced_accuracy=table.balanced_accuracy.mean(), accuracy=table.accuracy.mean()),
        dict(aggregation='pooled_out_of_fold', roc_auc=roc_auc_score(labels, probabilities),
             balanced_accuracy=balanced_accuracy_score(labels, probabilities >= .5),
             accuracy=accuracy_score(labels, probabilities >= .5))])
    summary.to_csv(output/'summary_metrics.csv', index=False)
    plot(table, curves, labels, probabilities, output)
    print(summary.to_string(index=False), flush=True)
    print(f'Saved: {output}/linear_probe_held_out.png', flush=True)


def plot(table, curves, labels, probabilities, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for fold, fpr, tpr, auc in curves:
        axes[0].plot(fpr, tpr, lw=1.7, label=f'Fold {fold}: AUC {auc:.2f}')
    axes[0].plot([0, 1], [0, 1], '--', color='#87909A', lw=1)
    axes[0].set(title=f'Held-out ROC · mean fold AUC {table.roc_auc.mean():.3f}',
                xlabel='False positive rate (D2 called D1)', ylabel='True positive rate (D1)',
                xlim=(0, 1), ylim=(0, 1.03))
    axes[0].legend(frameon=False, fontsize=9, loc='lower right')
    axes[1].bar(table.fold-.18, table.roc_auc, width=.35, color='#82559C', label='ROC AUC')
    axes[1].bar(table.fold+.18, table.balanced_accuracy, width=.35, color='#27877E', label='Balanced accuracy')
    axes[1].axhline(.5, color='#87909A', linestyle='--', lw=1)
    axes[1].set(title='Performance by held-out fold', xlabel='Fold', ylabel='Score',
                xticks=table.fold, xticklabels=[f'{r.fold}\nn={r.test_units}' for r in table.itertuples()], ylim=(0, 1.05))
    axes[1].legend(frameon=False, fontsize=9)
    matrix = confusion_matrix(labels, probabilities >= .5, labels=[1, 0])
    normalized = matrix/matrix.sum(axis=1, keepdims=True)
    axes[2].imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    for row in range(2):
        for column in range(2):
            axes[2].text(column, row, f'{matrix[row, column]}\n({normalized[row, column]:.1%})',
                         ha='center', va='center', fontsize=14,
                         color='white' if normalized[row, column] > .55 else '#233342')
    axes[2].set(title='All held-out predictions · threshold 0.5', xlabel='Predicted type', ylabel='True type',
                xticks=[0, 1], yticks=[0, 1], xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'])
    for ax in axes[:2]:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('D1 / D2 linear probe · reward − omission joint latents', fontsize=20, weight='bold')
    fig.text(.5, .9, f'{len(labels)} tagged neurons ({labels.sum()} D1, {(labels == 0).sum()} D2) · '
             '256 latent dimensions · 5-fold cross-validation grouped by session', ha='center', fontsize=12)
    fig.text(.045, .035,
             'L2 logistic regression: C=1, balanced class weights, seed=17. Scaling fitted on training folds only; no PCA or hyperparameter selection.\n'
             'Each neuron is tested once; no session crosses train/test within a fold. Balanced accuracy = mean D1/D2 recall; chance reference = 0.5.\n'
             'Probe evaluation holds out labels/sessions. The frozen nuCLR/reconstruction representation was previously trained using all sessions; animals can overlap folds.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.055, right=.98, top=.8, bottom=.24, wspace=.3)
    fig.savefig(output/'linear_probe_held_out.png', dpi=180, facecolor='white')
    plt.close(fig)
