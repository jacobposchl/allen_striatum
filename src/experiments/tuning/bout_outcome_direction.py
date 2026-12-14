"""Visualize held-out projections onto the actual 128D outcome decoder directions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from .bout_embedding_decoding import ridge_grid, far_from
from .bout_decoding_metrics import TrialMetric
from .bout_embedding_task_colors import OUTCOME_COLORS


def distributions(ax, values, outcome, weights, bins):
    for code, label in [(0, 'Omission'), (1, 'Reward')]:
        selected = outcome == code
        ax.hist(values[selected], bins=bins, weights=weights[selected], density=True,
                histtype='stepfilled', alpha=.22, color=OUTCOME_COLORS[label])
        ax.hist(values[selected], bins=bins, weights=weights[selected], density=True,
                histtype='step', linewidth=2, color=OUTCOME_COLORS[label], label=label)
    ax.set_xlabel('Outcome decoder score  ← omission-like      reward-like →', fontsize=11)
    ax.set_ylabel('Density within outcome')
    ax.spines[['top', 'right']].set_visible(False)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    decoding = source/'task_decoding'
    protocol = OmegaConf.load(decoding/'config.yaml')
    source_config = OmegaConf.load(source/'config.yaml')
    if protocol.encoder_signature != source_config.encoder_signature:
        raise ValueError('Decoder and embedding checkpoint identities differ')
    with np.load(decoding/'cache/held_out_predictions.npz') as cache:
        target_index = list(cache['target_names']).index('current_outcome')
        model_index = list(cache['models']).index('embedding')
        saved_prediction = cache['prediction'][target_index, model_index]
        outcome = cache['target'][target_index]
        trial_ids, trial_rows, point_units, folds = (
            cache[field] for field in ['trial_ids', 'point_trial_rows', 'point_unit_ids', 'outer_fold'])
    with np.load(source/'cache/cue_embeddings.npz') as cache:
        np.testing.assert_array_equal(cache['trial_index'], trial_ids)
        unit_rows = pd.Index(cache['unit_ids']).get_indexer(point_units)
        if (unit_rows < 0).any():
            raise ValueError('Decoder points do not match embedding units')
        vectors = cache['embedding'][trial_rows, unit_rows].astype(float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or not np.isfinite(outcome).all():
        raise ValueError('Invalid embedding vectors or outcome labels')
    counts = np.bincount(trial_rows, minlength=len(trial_ids))
    weights = 1/counts[trial_rows]
    ranks = pd.read_csv(decoding/'trial_folds.csv')
    np.testing.assert_array_equal(ranks.trial_index, trial_ids)
    np.testing.assert_array_equal(ranks.outer_fold, folds+1)
    choices = pd.read_csv(decoding/'regularization_choices.csv')
    choices = choices.loc[choices.target.eq('current_outcome') & choices.model.eq('embedding')].set_index('fold')
    prediction = np.full(len(trial_rows), np.nan)
    axes, directions = [], []
    fixed = None
    for fold in range(int(protocol.outer_folds)):
        test = folds == fold
        train = ~test & far_from(ranks.canonical_choice_rank.to_numpy(), test, int(protocol.purge_trials))
        alpha = float(choices.loc[fold+1, 'alpha'])
        row_test, row_train = test[trial_rows], train[trial_rows]
        projected, parameters = ridge_grid(vectors, outcome[trial_rows], weights, row_train, row_test,
                                           [alpha], return_parameters=True)
        w, intercept = parameters['direction'][:, 0], float(parameters['intercept'][0])
        prediction[row_test] = projected[:, 0]
        np.testing.assert_allclose(vectors[row_test] @ w+intercept, projected[:, 0], atol=1e-9)
        np.testing.assert_allclose(projected[:, 0], saved_prediction[row_test], atol=1e-6, rtol=1e-5)
        metric = TrialMetric(outcome[trial_rows[row_test]], projected[:, 0], trial_rows[row_test], True, len(trial_ids))
        axes.append(dict(fold=fold+1, intercept=intercept, weight_norm=np.linalg.norm(w), alpha=alpha,
                         train_trials=int(train.sum()), held_out_trials=int(test.sum()),
                         held_out_points=int(row_test.sum()), auc=metric(np.ones(len(trial_ids)))))
        directions.append(w)
        # The first chronological held-out block is a fixed example, not a best-performing selection.
        if fold == 0:
            unit_direction = w/np.linalg.norm(w)
            train_weights = weights[row_train]/weights[row_train].sum()
            mean = np.average(vectors[row_train], weights=train_weights, axis=0)
            residual = vectors[row_train]-mean
            residual -= (residual @ unit_direction)[:, None]*unit_direction[None]
            _, eigenvectors = np.linalg.eigh(residual.T @ (residual*train_weights[:, None]))
            orthogonal = eigenvectors[:, -1]
            if abs(orthogonal @ unit_direction) > 1e-8:
                raise ValueError('Display axis is not perpendicular to the outcome direction')
            fixed = dict(selected=row_test, vertical=(vectors[row_test]-mean) @ orthogonal,
                         orthogonal=orthogonal, mean=mean)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(axes).to_csv(output/'fold_axes.csv', index=False)
    direction_table = pd.DataFrame(np.array(directions).T, columns=[f'fold_{i+1}' for i in range(len(directions))])
    direction_table.insert(0, 'dimension', np.arange(1, vectors.shape[1]+1))
    direction_table.to_csv(output/'outcome_direction_weights.csv', index=False)
    pd.DataFrame({'dimension': np.arange(1, 129), 'training_mean': fixed['mean'],
                  'orthogonal_direction': fixed['orthogonal']}).to_csv(output/'fixed_view_vertical_axis.csv', index=False)
    consensus = np.bincount(trial_rows, weights=prediction, minlength=len(trial_ids))/counts
    pd.DataFrame(dict(trial_index=trial_ids, held_out_fold=folds+1, rewarded=outcome,
                      outcome_score=consensus, contributing_neurons=counts)).to_csv(output/'trial_outcome_scores.csv', index=False)
    summary = pd.read_csv(decoding/'decoding_summary.csv')
    summary = summary.loc[summary.target.eq('current_outcome') & summary.model.eq('embedding')].set_index('level')
    bins = np.linspace(min(prediction.min(), 0), max(prediction.max(), 1), int(cfg.bins)+1)
    fig, panels = plt.subplots(1, 2, figsize=(15, 6.7), sharex=True)
    for ax, level, values, labels, sample_weights, title in [
        (panels[0], 'neuron_trial', prediction, outcome[trial_rows], weights, 'One score per neuron–trial embedding'),
        (panels[1], 'trial_consensus', consensus, outcome, np.ones(len(outcome)), 'One score per trial · averaged across neurons')]:
        distributions(ax, values, labels, sample_weights, bins)
        row = summary.loc[level]
        ax.set_title(f'{title}\nWithin-block AUC {row.score:.3f}  [95% interval {row.ci_low:.3f}–{row.ci_high:.3f}]', fontsize=12)
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .89), ncol=2, frameon=False)
    fig.suptitle('December 10 · Separation along the outcome-decoding direction', fontsize=19, y=.98)
    fig.tight_layout(rect=(.015, .17, .99, .83), w_pad=3)
    fig.text(.045, .035, 'Every score is held out: direction learned from other trial blocks, with a 10-trial gap. Five fold-specific directions; all 128 dimensions used.\n'
             f'{len(prediction):,} neuron–trial embeddings · {len(outcome)} trials. Left: equal total weight per trial. Right: each trial contributes once.\n'
             'Histogram areas normalized separately by outcome. Scores are linear projections with an intercept, not calibrated reward probabilities.',
             fontsize=10, linespacing=1.6)
    fig.savefig(output/'held_out_outcome_direction.png', dpi=180, facecolor='white')
    plt.close(fig)

    selected = fixed['selected']
    values, labels = prediction[selected], outcome[trial_rows[selected]]
    order = np.random.default_rng(int(cfg.seed)).permutation(selected.sum())
    colors = np.where(labels == 1, OUTCOME_COLORS['Reward'], OUTCOME_COLORS['Omission'])
    fig, panels = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [1.25, 1]}, sharex=True)
    panels[0].scatter(values[order], fixed['vertical'][order], c=colors[order], s=3, alpha=.55, linewidths=0)
    panels[0].set(xlabel='Outcome decoder score  ← omission-like      reward-like →',
                  ylabel='Perpendicular embedding variation (training PC1)', title='A fixed direction in the full 128D space')
    panels[0].spines[['top', 'right']].set_visible(False)
    distributions(panels[1], values, labels, weights[selected], bins)
    panels[1].set_title(f'Same points projected onto the horizontal axis\nHeld-out block AUC {axes[0]["auc"]:.3f}', fontsize=12)
    fig.suptitle('December 10 · One fixed outcome axis · First held-out block', fontsize=19, y=.98)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color, label=label)
                        for label, color in OUTCOME_COLORS.items()], loc='upper center',
               bbox_to_anchor=(.5, .905), ncol=2, frameon=False)
    fig.tight_layout(rect=(.01, .16, .99, .84), w_pad=3)
    fig.text(.045, .035, f'Only the first {axes[0]["held_out_trials"]} held-out trials are displayed ({selected.sum():,} neuron–trial points). No UMAP.\n'
        'Horizontal direction and perpendicular display axis fitted using training trials only. Horizontal score = normalized embedding · decoder weights + intercept.\n'
        'The first chronological block was chosen as an example; the companion figure shows all five held-out blocks.', fontsize=10, linespacing=1.6)
    fig.savefig(output/'fixed_outcome_axis_first_block.png', dpi=180, facecolor='white')
    plt.close(fig)
    OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True),
        'encoder_signature': str(source_config.encoder_signature),
        'decoder_protocol': str(decoding/'config.yaml'),
        'projection': 'score = (embedding / L2_norm) @ fold_weights + fold_intercept',
        'reference_fold': 1, 'maximum_prediction_reconstruction_error': float(np.max(np.abs(prediction-saved_prediction)))}), output/'config.yaml')
    print(pd.DataFrame(axes).to_string(index=False), flush=True)
    print(output/'held_out_outcome_direction.png', flush=True)
    print(output/'fixed_outcome_axis_first_block.png', flush=True)
