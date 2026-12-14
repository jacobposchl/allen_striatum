"""Held-out performance and conditional label-shuffle controls for D1/D2 probes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.embeddings.cell_type_probe import PRIMARY


def plot(summary, groups, predictions, null, tests, output):
    colors = ['#365C99', '#D39C31', '#27877E']
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for column, scheme in enumerate(['Session', 'Animal']):
        for row, (metric, title) in enumerate([('auc', 'ROC AUC'), ('balanced_accuracy', 'Balanced accuracy')]):
            ax = axes[row, column]
            for i, model in enumerate(PRIMARY):
                points = groups.query('scheme == @scheme and model == @model and both_classes')[metric].to_numpy()
                ax.bar(i, np.mean(points), color=colors[i], alpha=.8, width=.65)
                jitter = np.linspace(-.17, .17, len(points))
                ax.scatter(i+jitter, points, color='#25323D', s=25, zorder=3)
                ax.text(i, 1.025, f'{np.mean(points):.3f}', ha='center', fontsize=11, weight='bold')
            ax.axhline(.5, ls='--', color='#667788', lw=1)
            ax.set(title=f'Held-out {scheme.lower()} · {title}', xticks=range(3),
                   xticklabels=PRIMARY, ylabel=title, ylim=(0, 1.10))
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('D1 versus D2 · residual nuCLR embeddings + waveform features', fontsize=17, weight='bold')
    fig.text(.5, .935, '198 tagged neurons · 124 D1 / 74 D2 · 128D embeddings · 8 high-coverage waveform features',
             ha='center', fontsize=11)
    fig.text(.06, .025,
             'Bars: equal-weight mean within held-out groups. Dots: individual groups with both labels (8 sessions or 4 animals); dashed line: 0.5.\n'
             'Session: 5 grouped folds. Animal: leave-one-animal-out. Regularization selected by inner grouped CV; imputation/scaling fitted within each fold.\n'
             'Balanced L2 logistic regression; threshold 0.5. No UMAP coordinates, anatomy labels, or optotagging-response predictors.\n'
             'Frozen nuCLR and label-free residualization previously used all recordings. Held-out-label evaluation, not a fully unseen-animal encoder test.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.06, right=.98, top=.87, bottom=.19, wspace=.25, hspace=.35)
    fig.savefig(output/'decoding_comparison.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8))
    for ax, scheme in zip(axes, ['Session', 'Animal']):
        part = predictions.query('model == "Combined" and scheme == @scheme')
        matrix = confusion_matrix(part.label, part.predicted_label, labels=['D1', 'D2'])
        normalized = matrix/matrix.sum(1, keepdims=True)
        ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{matrix[i,j]}\n{normalized[i,j]:.1%}', ha='center', va='center', fontsize=15,
                        color='white' if normalized[i,j] > .55 else '#25323D')
        ax.set(title=f'Held-out {scheme.lower()}', xlabel='Predicted type', ylabel='True type',
               xticks=[0, 1], yticks=[0, 1], xticklabels=['D1', 'D2'], yticklabels=['D1', 'D2'])
    fig.suptitle('Combined probe · pooled held-out predictions', fontsize=18, weight='bold')
    fig.text(.08, .035, 'All 198 tagged neurons, including the two single-class sessions. Threshold = 0.5.\n'
             'These pooled confusion matrices weight neurons equally; the main comparison weights scored groups equally.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.19, wspace=.30)
    fig.savefig(output/'combined_confusion_matrices.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, scheme in zip(axes, ['Session', 'Animal']):
        values = null.query('scheme == @scheme').macro_group_auc
        test = tests.query('scheme == @scheme').iloc[0]
        ax.hist(values, bins=15, color='#9BBDB8', edgecolor='white')
        ax.axvline(test.observed_macro_group_auc, color='#365C99', lw=2,
                   label=f'Observed AUC {test.observed_macro_group_auc:.3f}')
        ax.set(title=f'Held-out {scheme.lower()} · permutation p={test.permutation_p:.3f}',
               xlabel='Mean within-group ROC AUC', ylabel='Permutations')
        ax.legend(frameon=False, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Combined probe · labels shuffled within each session', fontsize=18, weight='bold')
    fig.text(.07, .025, 'Session/animal label proportions are preserved. Inner regularization selection is repeated for every shuffle.\n'
             f'{len(values)} shuffles per scheme; exploratory p-values are unadjusted across the two schemes. This controls group-level class-proportion confounding.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, top=.81, bottom=.23, wspace=.25)
    fig.savefig(output/'within_session_shuffle_control.png', dpi=180, facecolor='white')
    plt.close(fig)
