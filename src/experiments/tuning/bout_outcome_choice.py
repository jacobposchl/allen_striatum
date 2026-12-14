"""Evaluate saved outcome predictions within choice, without refitting decoders."""
from pathlib import Path

import numpy as np
import pandas as pd

from .bout_decoding_metrics import summarize_predictions


def run(cfg):
    source = Path(cfg.source)
    transfer = Path(cfg.output)
    output = transfer/'choice_stratified'
    output.mkdir(exist_ok=True)
    reference = pd.read_csv(source/'task_decoding/trial_predictions.csv')
    reference = reference.loc[reference.target.eq('current_outcome') & reference.model.eq('embedding')]
    trials = pd.read_csv(source/'trials.csv')
    reference = trials.merge(reference, left_on='stored_trial_index', right_on='trial_index',
                             validate='one_to_one', how='left', suffixes=('_cache', ''))
    np.testing.assert_allclose(reference.rewarded, reference.actual)
    reference = reference.rename(columns={'prediction': 'outcome_score'})
    sessions = [('dec10', 'December 10 · held-out', reference)]
    sessions += [(s.name, s.label, pd.read_csv(transfer/f'{s.name}_trial_predictions.csv')) for s in cfg.sessions]
    results, differences = [], []
    for name, label, frame in sessions:
        if not frame.stored_trial_index.is_monotonic_increasing:
            raise ValueError('Trials must be chronological')
        n = len(frame)
        rng = np.random.default_rng(int(cfg.seed))
        bootstrap = []
        for _ in range(500):
            starts = rng.integers(n, size=int(np.ceil(n/20)))
            sample = ((starts[:, None]+np.arange(20)) % n).ravel()[:n]
            bootstrap.append(np.bincount(sample, minlength=n))
        folds = frame.fold.to_numpy() if name == 'dec10' else np.zeros(n, int)
        boot_scores = []
        for choice, choice_label in [(0, 'Left'), (1, 'Right')]:
            take = frame.animal_response.eq(choice) & np.isfinite(frame.outcome_score)
            rows = np.flatnonzero(take)
            selected = frame.loc[take]
            metrics, boot = summarize_predictions(selected.rewarded.to_numpy(), selected.outcome_score.to_numpy(),
                rows, True, n, bootstrap, folds)
            results.append(dict(session=name, label=label, choice=choice_label,
                rewarded=int(selected.rewarded.sum()), omission=int((selected.rewarded == 0).sum()), **metrics))
            boot_scores.append(boot)
        delta = boot_scores[1]-boot_scores[0]
        lo, hi = np.nanquantile(delta, [.025, .975])
        differences.append(dict(session=name, right_minus_left=results[-1]['score']-results[-2]['score'],
                                ci_low=lo, ci_high=hi))
    summary = pd.DataFrame(results)
    summary.to_csv(output/'outcome_by_choice.csv', index=False)
    pd.DataFrame(differences).to_csv(output/'choice_auc_difference.csv', index=False)
    plot(summary, sessions, output)
    (output/'methods.txt').write_text(
        'Same outcome decoders as the preceding analysis; split evaluation by choice, no choice-specific refitting.\n'
        'One prediction per trial: mean score over active neuron embeddings. Fixed threshold 0.5.\n'
        'December 10 uses saved nested, purged, out-of-fold predictions and trial-count-weighted within-fold AUC.\n'
        'Target sessions use one frozen December 10 decoder and full-session AUC within each choice.\n'
        'Intervals: 500 circular moving-block bootstrap samples of 20 chronological trials, before choice filtering.\n'
        'Right-minus-left AUC intervals use paired resamples. Intervals are conditional on fitted decoders and unadjusted for multiple comparisons.\n'
        'All sessions were included in encoder training; target sessions were unseen by the outcome decoder.\n')
    print(summary[['label', 'choice', 'trials', 'rewarded', 'omission', 'score', 'ci_low', 'ci_high', 'balanced_accuracy']].to_string(index=False))
    print(pd.DataFrame(differences).to_string(index=False))
    print(output/'outcome_by_choice.png')


def plot(summary, sessions, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6))
    for choice, shift, color in [('Left', -.12, '#3274a1'), ('Right', .12, '#b65092')]:
        data = summary.loc[summary.choice.eq(choice)]
        ax.errorbar(data.score, np.arange(4)+shift,
            xerr=np.maximum(0, np.vstack([data.score-data.ci_low, data.ci_high-data.score])),
            fmt='o', color=color, capsize=4, label=f'{choice} choice')
    ax.set_yticks(np.arange(4), [label for _, label, _ in sessions])
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='Outcome ROC AUC (0.5 = chance)',
           title='Outcome decoding separated by choice\nDecember 10 decoder → other sessions')
    ax.axvline(.5, color='gray', ls='--', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper left')
    fig.text(.04, .035, 'Mean prediction across neurons per trial. Bars: 95% trial-block bootstrap intervals.\n'
             'December 10: within-fold held-out AUC. Other sessions: frozen decoder, evaluated within choice.', fontsize=10)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(output/'outcome_by_choice.png', dpi=180)
    plt.close(fig)
