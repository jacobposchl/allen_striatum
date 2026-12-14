"""Choice-specific outcome directions trained only on December 10."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from .bout_outcome_transfer import load_cache
from .bout_embedding_decoding import ridge_grid, far_from
from .bout_decoding_metrics import summarize_predictions


def fit_choice(vectors, rows, target, ranks, folds, choice_trials, protocol):
    counts = np.bincount(rows, minlength=len(target))
    weights = 1/counts[rows]
    predictions = np.full(len(rows), np.nan)
    final_errors = np.zeros(len(protocol.alphas))
    details = []
    for fold in np.unique(folds):
        held_out = folds == fold
        test = held_out & choice_trials
        if not test.any():
            continue
        train = choice_trials & ~held_out & far_from(ranks, held_out, int(protocol.purge_trials))
        errors = np.zeros(len(protocol.alphas))
        for inner_ids in np.array_split(np.flatnonzero(train), int(protocol.inner_folds)):
            validation = np.zeros(len(target), bool)
            validation[inner_ids] = True
            inner_train = train & ~validation & far_from(ranks, validation, int(protocol.purge_trials))
            if inner_train.sum() < 20 or np.unique(target[inner_train]).size != 2:
                raise ValueError('Insufficient inner training data')
            pred = ridge_grid(vectors, target[rows], weights, inner_train[rows], validation[rows], protocol.alphas)
            errors += np.sum(weights[validation[rows], None]*(pred-target[rows[validation[rows]], None])**2, axis=0)
        alpha = float(protocol.alphas[int(np.argmin(errors))])
        if np.unique(target[train]).size != 2 or (train & held_out).any():
            raise ValueError('Invalid training split')
        pred = ridge_grid(vectors, target[rows], weights, train[rows], test[rows], protocol.alphas)
        predictions[test[rows]] = pred[:, list(protocol.alphas).index(alpha)]
        # Outer labels select only the final deployment alpha, never their own held-out predictions.
        final_errors += np.sum(weights[test[rows], None]*(pred-target[rows[test[rows]], None])**2, axis=0)
        details.append(dict(fold=int(fold), alpha=alpha, train_trials=int(train.sum()), test_trials=int(test.sum())))
    if not np.isfinite(predictions[choice_trials[rows]]).all():
        raise ValueError('Incomplete held-out predictions')
    alpha = float(protocol.alphas[int(np.argmin(final_errors))])
    _, params = ridge_grid(vectors, target[rows], weights, choice_trials[rows], choice_trials[rows],
                          [alpha], return_parameters=True)
    return predictions, params['direction'][:, 0], float(params['intercept'][0]), alpha, details, final_errors


def run(cfg):
    source, transfer = Path(cfg.source), Path(cfg.output)
    output = transfer/'choice_specific_decoders'
    output.mkdir(exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    protocol = OmegaConf.load(source/'task_decoding/config.yaml')
    trials, _, rows, _, vectors = load_cache(source)
    assignment = pd.read_csv(source/'task_decoding/trial_folds.csv')
    np.testing.assert_array_equal(assignment.trial_index, trials.stored_trial_index)
    ranks, folds = assignment.canonical_choice_rank.to_numpy(), assignment.outer_fold.to_numpy()
    target = trials.rewarded.to_numpy(float)
    directions, intercepts, predictions, selections, validation = [], [], [], [], []
    for choice, label in [(0, 'Left'), (1, 'Right')]:
        take = trials.animal_response.eq(choice).to_numpy()
        pred, direction, intercept, alpha, details, errors = fit_choice(vectors, rows, target, ranks, folds, take, protocol)
        directions.append(direction)
        intercepts.append(intercept)
        predictions.append(pred)
        selections.extend(dict(choice=label, **detail) for detail in details)
        validation.extend(dict(choice=label, alpha=float(a), validation_mse=float(e/take.sum()), selected=a == alpha)
                          for a, e in zip(protocol.alphas, errors))
        print(f'{label}: fitted on {take.sum()} December 10 trials; final alpha={alpha:g}.', flush=True)
    directions, intercepts = np.asarray(directions), np.asarray(intercepts)
    np.savez_compressed(output/'cache/frozen_decoders.npz', direction=directions, intercept=intercepts,
                        choice=np.array(['Left', 'Right']), threshold=.5)
    pd.DataFrame(selections).to_csv(output/'nested_regularization.csv', index=False)
    pd.DataFrame(validation).to_csv(output/'deployment_regularization.csv', index=False)
    pd.DataFrame(directions.T, columns=['Left', 'Right']).rename_axis('dimension').to_csv(output/'directions.csv')
    point_pred = np.where(trials.animal_response.to_numpy()[rows] == 0, predictions[0], predictions[1])
    source_counts = np.bincount(rows, minlength=len(trials))
    source_scores = np.bincount(rows, weights=point_pred, minlength=len(trials))/source_counts
    shared = pd.read_csv(source/'task_decoding/trial_predictions.csv')
    shared = shared.loc[shared.target.eq('current_outcome') & shared.model.eq('embedding')]
    shared = shared.set_index('trial_index').loc[trials.stored_trial_index, 'prediction'].to_numpy()
    sessions = [('dec10', 'December 10 · held-out', trials, source_scores, shared, folds)]
    signature = OmegaConf.load(source/'config.yaml').encoder_signature
    for session in cfg.sessions:
        cache_path = Path(cfg.embedding_root)/session.name
        if OmegaConf.load(cache_path/'config.yaml').encoder_signature != signature:
            raise ValueError('Encoder mismatch')
        frame, _, target_rows, _, x = load_cache(cache_path)
        choices = frame.animal_response.to_numpy(int)
        scores = np.sum(x*directions[choices[target_rows]], axis=1)+intercepts[choices[target_rows]]
        counts = np.bincount(target_rows, minlength=len(frame))
        consensus = np.divide(np.bincount(target_rows, weights=scores, minlength=len(frame)), counts,
                              out=np.full(len(frame), np.nan), where=counts > 0)
        baseline = pd.read_csv(transfer/f'{session.name}_trial_predictions.csv')
        np.testing.assert_array_equal(baseline.stored_trial_index, frame.stored_trial_index)
        sessions.append((session.name, session.label, frame, consensus, baseline.outcome_score.to_numpy(), np.zeros(len(frame), int)))
    summaries, differences = [], []
    for name, label, frame, scores, shared_scores, session_folds in sessions:
        n = len(frame)
        rng = np.random.default_rng(int(cfg.seed))
        bootstrap = []
        for _ in range(int(protocol.bootstrap_repeats)):
            block = int(protocol.bootstrap_block_trials)
            starts = rng.integers(n, size=int(np.ceil(n/block)))
            sample = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
            bootstrap.append(np.bincount(sample, minlength=n))
        saved = frame[['stored_trial_index', 'animal_response', 'rewarded']].copy()
        saved['choice_specific_score'], saved['shared_score'] = scores, shared_scores
        saved['fold'] = session_folds
        saved.to_csv(output/f'{name}_trial_predictions.csv', index=False)
        for choice, choice_label in [(0, 'Left'), (1, 'Right')]:
            take = frame.animal_response.eq(choice).to_numpy() & np.isfinite(scores) & np.isfinite(shared_scores)
            ids = np.flatnonzero(take)
            boots, observed = [], []
            for model, values in [('Shared', shared_scores), ('Choice-specific', scores)]:
                result, boot = summarize_predictions(frame.rewarded.to_numpy()[ids], values[ids], ids,
                    True, n, bootstrap, session_folds)
                summaries.append(dict(session=name, label=label, choice=choice_label, model=model, **result))
                boots.append(boot)
                observed.append(result['score'])
            lo, hi = np.nanquantile(boots[1]-boots[0], [.025, .975])
            differences.append(dict(session=name, choice=choice_label, auc_improvement=observed[1]-observed[0], ci_low=lo, ci_high=hi))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'outcome_by_choice.csv', index=False)
    pd.DataFrame(differences).to_csv(output/'paired_improvements.csv', index=False)
    plot(summary, output)
    (output/'methods.txt').write_text(
        'Separate left/right 128D ridge outcome decoders, trained on December 10 only. Equal total weight per trial.\n'
        'L2-normalized active neuron-trial embeddings; train-only feature standardization absorbed into saved weights and intercepts.\n'
        'December 10: original five chronological outer blocks, ten canonical-choice-trial purge, nested three-block regularization selection.\n'
        'Right-choice evaluation skips the first outer block, which contains no right choices. Inner blocks partition eligible training trials chronologically.\n'
        'Final deployment alpha selected by source-only outer-block validation MSE; each final decoder then fitted on all corresponding source-choice trials.\n'
        'Each target trial scored by its matching choice decoder, without target fitting, calibration, or sign reversal; fixed threshold 0.5.\n'
        'Trial prediction is the mean of active neuron scores. Source AUC averaged within outer folds; target AUC within choice across the session.\n'
        '500 circular chronological 20-trial block bootstrap samples; paired comparisons use identical resamples for shared and choice-specific predictions.\n'
        'Intervals conditional on fitted decoders, unadjusted exploratory comparisons. All sessions were seen during encoder training.\n')
    print(summary.loc[summary.model.eq('Choice-specific'), ['label', 'choice', 'score', 'ci_low', 'ci_high', 'balanced_accuracy']].to_string(index=False))
    print(pd.DataFrame(differences).to_string(index=False))
    print(output/'choice_specific_transfer.png', flush=True)


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, choice in zip(axes, ['Left', 'Right']):
        for model, shift, color in [('Shared', -.1, '#999999'), ('Choice-specific', .1, '#2568a5')]:
            part = summary.loc[summary.choice.eq(choice) & summary.model.eq(model)]
            ax.errorbar(part.score, np.arange(4)+shift,
                xerr=np.maximum(0, np.vstack([part.score-part.ci_low, part.ci_high-part.score])),
                fmt='o', color=color, capsize=3, label=model)
        ax.axvline(.5, color='gray', ls='--', lw=1)
        ax.set(xlim=(0, 1), title=f'{choice} choice', xlabel='Outcome ROC AUC (0.5 = chance)')
        ax.set_yticks(np.arange(4), part.label)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc='upper left')
    fig.suptitle('Separate left/right outcome decoders · Trained on December 10', fontsize=17)
    fig.text(.03, .035, 'December 10: nested held-out predictions. Other sessions: frozen matching-choice decoder.\n'
             'Mean score across neurons per trial; 95% trial-block bootstrap intervals. Gray: previous shared decoder.', fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, .94))
    fig.savefig(output/'choice_specific_transfer.png', dpi=180)
    plt.close(fig)
