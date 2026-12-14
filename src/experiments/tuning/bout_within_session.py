"""Nested held-out outcome decoding within each target recording."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from .bout_outcome_transfer import load_cache
from .bout_embedding_decoding import cross_validate
from .bout_decoding_metrics import summarize_predictions


def run(cfg):
    transfer = Path(cfg.output)
    output = transfer/'within_session'
    output.mkdir(exist_ok=True)
    protocol = OmegaConf.load(Path(cfg.source)/'task_decoding/config.yaml')
    signature = OmegaConf.load(Path(cfg.source)/'config.yaml').encoder_signature
    summaries, differences, selections = [], [], []
    for session in cfg.sessions:
        path = Path(cfg.embedding_root)/session.name
        if OmegaConf.load(path/'config.yaml').encoder_signature != signature:
            raise ValueError('Encoder signature mismatch')
        trials, _, rows, _, vectors = load_cache(path)
        n = len(trials)
        if not trials.stored_trial_index.is_monotonic_increasing:
            raise ValueError('Trials must be chronological')
        # Eligible-trial ranks make the ten-trial gap conservative when excluded trials intervene.
        ranks = np.arange(n)
        folds = np.empty(n, int)
        for fold, ids in enumerate(np.array_split(ranks, int(protocol.outer_folds))):
            folds[ids] = fold
        target = trials.rewarded.to_numpy(float)
        prediction, details = cross_validate(vectors, rows, target, ranks, folds, protocol)
        selections.extend(dict(session=session.name, **detail) for detail in details)
        counts = np.bincount(rows, minlength=n)
        if (counts == 0).any():
            raise ValueError('Trial without active neuron embeddings')
        scores = np.bincount(rows, weights=prediction, minlength=n)/counts
        baseline = pd.read_csv(transfer/f'{session.name}_trial_predictions.csv')
        np.testing.assert_array_equal(baseline.stored_trial_index, trials.stored_trial_index)
        np.testing.assert_array_equal(baseline.rewarded, target)
        shared = baseline.outcome_score.to_numpy()
        saved = trials[['stored_trial_index', 'goCue_start_time', 'animal_response', 'rewarded']].copy()
        saved['fold'], saved['within_session_score'], saved['dec10_score'] = folds+1, scores, shared
        saved.to_csv(output/f'{session.name}_trial_predictions.csv', index=False)
        rng = np.random.default_rng(int(cfg.seed))
        bootstrap = []
        block = int(protocol.bootstrap_block_trials)
        for _ in range(int(protocol.bootstrap_repeats)):
            starts = rng.integers(n, size=int(np.ceil(n/block)))
            sample = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
            bootstrap.append(np.bincount(sample, minlength=n))
        for choice, label in [(None, 'All'), (0, 'Left'), (1, 'Right')]:
            ids = ranks if choice is None else np.flatnonzero(trials.animal_response.eq(choice))
            boots, observed = [], []
            for model, values in [('December 10 transfer', shared), ('Within-session', scores)]:
                result, boot = summarize_predictions(target[ids], values[ids], ids, True, n, bootstrap, folds)
                summaries.append(dict(session=session.name, label=session.label, choice=label, model=model,
                    rewarded=int(target[ids].sum()), omission=int((target[ids] == 0).sum()), **result))
                boots.append(boot)
                observed.append(result['score'])
            lo, hi = np.nanquantile(boots[1]-boots[0], [.025, .975])
            differences.append(dict(session=session.name, choice=label, auc_improvement=observed[1]-observed[0],
                                    ci_low=lo, ci_high=hi))
        print(f'{session.label}: nested held-out predictions complete ({n} trials).', flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'decoding_summary.csv', index=False)
    pd.DataFrame(differences).to_csv(output/'paired_improvements.csv', index=False)
    pd.DataFrame(selections).to_csv(output/'regularization_choices.csv', index=False)
    plot(summary, output)
    (output/'methods.txt').write_text(
        'One shared 128D ridge outcome decoder per session, trained on both choices; reported overall and stratified by choice.\n'
        'Same frozen lick-informed NuCLR checkpoint. Active neuron-trial vectors L2 normalized. Equal total fitting weight per trial.\n'
        'Five contiguous blocks of eligible trials; ten eligible-trial gaps around outer and inner validation blocks.\n'
        'Nested three-block validation selects ridge alpha by weighted MSE; all scaling fitted only on training data.\n'
        'Each trial prediction averages held-out predictions over active neurons. Fixed decision threshold 0.5.\n'
        'Primary AUC is trial-count-weighted within-block AUC, excluding single-outcome blocks. Pooled AUC also saved.\n'
        'Frozen December 10 predictions rescored on identical trials and blocks for a matched comparison.\n'
        '500 circular moving-block bootstrap samples of 20 eligible chronological trials, before choice filtering.\n'
        'Intervals conditional on fitted models, exploratory and unadjusted. Encoder had seen these recordings; outcome decoders hold out the evaluated trials.\n')
    print(summary.loc[summary.model.eq('Within-session'), ['label', 'choice', 'trials', 'score', 'ci_low', 'ci_high', 'balanced_accuracy', 'pooled_score']].to_string(index=False))
    print(pd.DataFrame(differences).to_string(index=False))
    print(output/'within_session_outcome.png')


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    for ax, choice in zip(axes, ['All', 'Left', 'Right']):
        for model, shift, color in [('December 10 transfer', -.1, '#999999'), ('Within-session', .1, '#2568a5')]:
            data = summary.loc[summary.choice.eq(choice) & summary.model.eq(model)]
            ax.errorbar(data.score, np.arange(3)+shift,
                xerr=np.maximum(0, np.vstack([data.score-data.ci_low, data.ci_high-data.score])),
                fmt='o', color=color, capsize=3, label=model)
        ax.set(xlim=(0, 1), title='Both choices' if choice == 'All' else f'{choice} choice', xlabel='Held-out within-block outcome AUC')
        ax.set_yticks(np.arange(3), data.label)
        ax.axvline(.5, color='gray', ls='--', lw=1)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc='upper left', fontsize=9)
    fig.suptitle('Outcome decoding within each session', fontsize=19)
    fig.text(.03, .035, 'Five chronological held-out blocks · nested regularization · 10-trial gaps · mean prediction across neurons\n'
             '95% trial-block bootstrap intervals. Both decoders evaluated on identical blocks; 0.5 = chance.', fontsize=10)
    fig.tight_layout(rect=(0, .14, 1, .93))
    fig.savefig(output/'within_session_outcome.png', dpi=180)
    plt.close(fig)
