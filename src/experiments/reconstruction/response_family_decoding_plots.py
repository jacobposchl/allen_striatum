"""Prediction scores and methods for fixed response-family decoding."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.experiments.reconstruction.response_family_decoding import TARGETS, MODELS


def plot(cfg, summary, gains):
    output = Path(cfg.output)
    colors = {'dummy': '#999999', 'frequencies': '#159eae', 'neurons': '#7b3294',
              'context': '#d4891c', 'combined': '#198549'}
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 1, figsize=(13, 11), gridspec_kw={'height_ratios': [3, 1.25]})
        fig.subplots_adjust(left=.30, right=.97, top=.85, bottom=.08, hspace=.37)
        for ax, regression in zip(axes, [False, True]):
            targets = [target for target in TARGETS if target.endswith('_history') == regression]
            for row, target in enumerate(targets):
                chance = 0 if regression else (.25 if target == 'condition' else .5)
                ax.plot([chance, chance], [row - .43, row + .43], color='#cccccc', lw=2, zorder=0)
                for index, model in enumerate(MODELS):
                    record = summary[(summary.target == target) & (summary.model == model)].iloc[0]
                    y = row + (index - 2) * .14
                    ax.plot([record.low, record.high], [y, y], color=colors[model], lw=1.6)
                    ax.scatter(record.score, y, color=colors[model], s=28, zorder=3)
            ax.set(yticks=np.arange(len(targets)), yticklabels=[TARGETS[t] for t in targets],
                   ylim=(len(targets) - .5, -.5),
                   xlabel='Out-of-fold R²' if regression else 'Out-of-fold balanced accuracy')
            if not regression:
                ax.set_xlim(0, 1.02)
            ax.grid(axis='x', color='#eeeeee', zorder=0)
        fig.suptitle('December 10 · What do response-family assignments predict?', fontsize=19, y=.98)
        fig.text(.5, .943, '5 contiguous test folds · Purged trial histories · Nested regularization selection', ha='center')
        fig.legend(handles=[Line2D([], [], marker='o', color=color, label=MODELS[model])
                            for model, color in colors.items()], loc='upper center',
                   bbox_to_anchor=(.5, .922), ncol=3, frameon=False)
        fig.savefig(output / 'response_family_decoding.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8">
<title>Response-family decoding</title><style>body{font:16px system-ui;max-width:1350px;margin:32px auto;padding:0 24px}img{max-width:100%}p{line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px}</style>
<h1>December 10 · Behavior decoding from response families</h1>
<p>Each observation is one trial. Neural predictors are the 318 neurons’ current family assignments, represented by six indicators per neuron (1,908 features). A separate model uses only the six population-wide family fractions. No PCA, UMAP, temporal smoothing, future neural states, anatomy, or cell labels enter the decoder.</p>
<p>Classification uses L2-regularized, class-balanced linear ridge classifiers. History fractions use ridge regression. Five contiguous outer folds span the recording; training can precede and follow the held-out block. All training footprints [trial − 5, trial + 1] must be disjoint from the entire test block’s footprint. Three nested contiguous folds choose regularization from 1, 10, 100, 1000. Imputation, centering, and scaling fit on training rows only. This is within-session blocked cross-validation, not a forward-only deployment test.</p>
<p>History is the immediately preceding five actual task trials, excluding the current trial. Trials with missing constituents are excluded rather than treating the next retained trial as consecutive. Next-choice and next-outcome targets require the next actual trial and its respective event after the current 3-second response window. Per-task eligible counts are in the score table.</p>
<p>The behavior/context baseline uses recording time (through cubic), bout duration, response latency, and both programmed reward probabilities. For current-task targets it also uses prior choice/outcome and five-trial history; current choice is additionally available for outcome. For past/history targets it uses current choice/outcome and their interaction, with no previous-trial labels. For next choice and outcome it uses current task labels plus prior history, never the next trial’s behavior. Exact fields are saved below. Combined models add the current neural family indicators.</p>
<p><strong>Scope:</strong> The reconstruction model and six response templates were already learned from this session and are frozen. Outer-fold labels are withheld from decoder fitting, but this is not an end-to-end held-out representation-learning experiment. Families derive from a population model supplied with licking-bout events, so successful decoding does not establish independent information in each neuron or purely spike-driven encoding. Current outcome/choice decoding uses activity during the trial, not prediction before the outcome occurs.</p>
<p>Intervals resample paired contiguous blocks of 20 eligible test observations separately within each outer fold (1,000 draws), conditional on the fitted out-of-fold predictions. They do not include retraining uncertainty. Gray reference segments indicate chance balanced accuracy (0.5 binary; 0.25 four-way) or R² = 0. Negative R² means worse squared error than the overall target mean. These exploratory scores do not establish causal coding or cross-session generalization.</p>
<img src="response_family_decoding.png" alt="Cross-validated response-family decoding">
<h2>Scores</h2>''' + summary.to_html(index=False, float_format=lambda x: f'{x:.3f}')
    + '<h2>Paired score improvements</h2>' + gains.to_html(index=False, float_format=lambda x: f'{x:.3f}')
    + '<p><a href="predictions.csv">Out-of-fold predictions</a> · <a href="fold_audit.csv">Fold trial counts</a> · <a href="fold_scores.csv">Fold scores and regularization</a> · <a href="context_features.csv">Context predictors</a></p>')
