"""Visualize exact probe features alongside primary nested-CV confusion counts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from matplotlib.ticker import PercentFormatter
from sklearn.preprocessing import StandardScaler
from umap import UMAP


def run(source, seed=42, neighbors=15, min_dist=.15):
    source = Path(source)
    output = source / 'cp_tagged_outcome_decoding'
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    selected = metadata.ccf_acronym.eq('CP') & metadata.label.isin(['D1', 'D2'])
    units = metadata.loc[selected].reset_index(drop=True)
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        width = saved['joint_contrasts'].shape[1] // 3
        values = saved['joint_contrasts'][selected, width:2 * width].astype(float)
    if len(units) < neighbors + 1 or not np.isfinite(values).all():
        raise ValueError('Invalid outcome features or too few tagged CP neurons.')
    predictions = pd.read_csv(source / 'cp_contrast_decoding/neuron_predictions.csv')
    predictions = predictions[(predictions.feature == 'joint_outcome') & (predictions.repeat == 0)]
    if predictions.unit_id.duplicated().any() or set(predictions.unit_id) != set(units.id):
        raise ValueError('Expected one out-of-fold prediction per tagged CP neuron.')
    predictions = predictions.set_index('unit_id').loc[units.id].reset_index()
    truth = units.label.eq('D2').to_numpy(dtype=int)
    np.testing.assert_array_equal(truth, predictions.true_d2)
    if predictions.fold.nunique() != 5:
        raise ValueError('Expected five outer folds.')
    probability = predictions.probability_d2.to_numpy()
    matrix = confusion_matrix(truth, probability >= .5, labels=[0, 1])
    fractions = matrix / matrix.sum(1, keepdims=True)
    accuracy = balanced_accuracy_score(truth, probability >= .5)
    fold_scores = pd.DataFrame([
        dict(fold=int(fold) + 1, neurons=len(group),
             balanced_accuracy=balanced_accuracy_score(group.true_d2, group.probability_d2 >= .5))
        for fold, group in predictions.groupby('fold', sort=True)
    ])
    fold_scores.to_csv(output / 'primary_fold_balanced_accuracy.csv', index=False)

    coordinates = UMAP(n_components=2, n_neighbors=neighbors, min_dist=min_dist, metric='euclidean',
                       random_state=seed, n_jobs=1).fit_transform(StandardScaler().fit_transform(values))
    if not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite UMAP coordinates.')
    table = units[['id', 'label', 'ccf_acronym']].copy()
    table['umap_1'], table['umap_2'] = coordinates.T
    table['held_out_probability_d2'] = probability
    table['outer_fold'] = predictions.fold.to_numpy()
    table.to_csv(output / 'tagged_cp_outcome_coordinates_predictions.csv', index=False)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    fig.subplots_adjust(left=.10, right=.97, bottom=.10, top=.78)
    for label, color in [('D1', '#8534a0'), ('D2', '#008637')]:
        mask = units.label.eq(label).to_numpy()
        ax.scatter(*coordinates[mask].T, s=65, c=color, edgecolors='white', linewidths=.5,
                   alpha=.95, label=label)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.set_title('Reward − omission vector UMAP\nOne dot = one neuron', fontsize=13, pad=14)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#dddddd',
              framealpha=.95, fontsize=11, handletextpad=.4, borderpad=.5)
    fig.suptitle('December 10 · Tagged CP neurons', fontsize=16, y=.97)
    umap_path = output / 'cp_tagged_outcome_umap.png'
    fig.savefig(umap_path, dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.75, wspace=.40)
    axes[0].imshow(fractions, cmap='Blues', vmin=0, vmax=1)
    for row in range(2):
        for col in range(2):
            axes[0].text(col, row, f'{matrix[row, col]}\n({fractions[row, col]:.1%})',
                         ha='center', va='center', fontsize=17,
                         color='white' if fractions[row, col] > .6 else '#202020')
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'],
                xlabel='Predicted cell type', ylabel='True cell type')
    axes[0].set_title(f'Balanced accuracy {accuracy:.1%}', fontsize=13, pad=14)
    axes[0].tick_params(length=0, labelsize=12)
    for spine in axes[0].spines.values():
        spine.set_visible(False)
    axes[1].bar(fold_scores.fold, fold_scores.balanced_accuracy, width=.65, color='#4285ac', zorder=3)
    for row in fold_scores.itertuples():
        axes[1].text(row.fold, row.balanced_accuracy + .025, f'{row.balanced_accuracy:.1%}',
                     ha='center', va='bottom', fontsize=11)
    axes[1].axhline(.5, color='#777777', ls='--', lw=1, zorder=2)
    axes[1].set(xlabel='Fold', ylabel='Balanced accuracy', xticks=fold_scores.fold,
                ylim=(0, 1), yticks=np.linspace(0, 1, 6))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title('Held-out accuracy by fold', fontsize=13, pad=14)
    axes[1].spines[['top', 'right']].set_visible(False)
    axes[1].grid(axis='y', alpha=.15, zorder=0)
    fig.suptitle('December 10 · Tagged CP neurons\nChoice-balanced reward − omission joint representation',
                 fontsize=17, y=.97)
    path = output / 'cp_tagged_outcome_decoding_performance.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'{len(units)} neurons; {width} features; confusion counts: {matrix.tolist()}', flush=True)
    print(fold_scores.to_string(index=False), flush=True)
    print(umap_path.resolve(), flush=True)
    print(path.resolve(), flush=True)
