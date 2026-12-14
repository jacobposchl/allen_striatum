"""Scientific figures for response-family replication across model fits."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {'Adapted': '#2878b5', 'Independent': '#d95f32'}


def plot(cfg, tables, reference, times):
    output = Path(cfg.output)
    curves, matches = tables['response_templates'], tables['matched_templates']
    similarities = tables['all_template_similarities']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, ax in enumerate(axes.flat, 1):
        ax.plot(times, reference[i - 1], color='#333333', lw=2.4, label='December 10')
        title = [f'December 10 R{i}']
        for name, color in COLORS.items():
            candidates = similarities[(similarities.run == name) & (similarities.reference_family == i)]
            match = candidates.loc[candidates.shape_correlation.idxmax()]
            chosen = curves[(curves.run == name) & curves.families.eq(6) & curves.family.eq(match.new_family)]
            ax.plot(chosen.time_s, chosen.template, color=color, lw=2, label=f'April 9 · {name.lower()}')
            title.append(f'{name} A{int(match.new_family)}: r={match.shape_correlation:.2f}')
        ax.set_title('\n'.join(title), fontsize=11)
        ax.axvline(0, color='#16a34a', lw=.8)
        ax.axhline(0, color='#cccccc', lw=.7)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle('Do independently discovered April 9 response families resemble December 10?', fontsize=16)
    fig.supxlabel('Time from lick-bout onset (s)', y=.075)
    fig.supylabel('Baseline-relative response / fixed neuron scale')
    fig.text(.5, .02, 'Six families discovered separately in each April 9 fit; each December curve is shown with its highest-correlation April curve.\n'
             'April curves may be reused across panels (A1–A6 are new labels). No imposed one-to-one correspondence; amplitudes are not rescaled.', ha='center', fontsize=10)
    fig.tight_layout(rect=[.02, .1, 1, .96])
    fig.savefig(output / 'cross_session_response_templates.png', dpi=cfg.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, name in zip(axes, COLORS):
        matrix = similarities[similarities.run == name].pivot(index='reference_family', columns='new_family', values='shape_correlation').to_numpy()
        im = ax.imshow(matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center', color='white' if abs(matrix[i, j]) > .6 else 'black')
        ax.set(xticks=range(6), xticklabels=[f'A{k}' for k in range(1, 7)],
               yticks=range(6), yticklabels=[f'R{k}' for k in range(1, 7)],
               xlabel='New April 9 families', ylabel='December 10 families', title=name)
    fig.subplots_adjust(left=.07, right=.88, top=.85, bottom=.19, wspace=.2)
    fig.colorbar(im, cax=fig.add_axes([.91, .24, .015, .55]), label='Temporal shape correlation')
    fig.suptitle('Every cross-session template pairing · no forced one-to-one match', fontsize=16)
    fig.text(.5, .06, 'A1–A6 are independently discovered labels, sorted by mean response; they are not December R1–R6.\n'
             'Correlation compares temporal shape, not response amplitude or task information.', ha='center', fontsize=10)
    fig.savefig(output / 'all_template_similarities.png', dpi=cfg.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for i, ax in enumerate(axes.flat, 1):
        match = matches[(matches.run == 'Independent') & (matches.new_family == i)].iloc[0]
        chosen = curves[(curves.run == 'Independent') & curves.families.eq(6) & curves.family.eq(i)]
        ax.plot(chosen.time_s, chosen.template, color=COLORS['Independent'], lw=2, label='Independent April 9 template')
        ax.plot(chosen.time_s, chosen.observed_hidden, color='#222222', lw=1.8, label='Observed April 9 hidden bins')
        ax.set_title(f'New April 9 family A{i}\nTemplate / observed shape r={match.hidden_observed_correlation:.2f}', fontsize=11)
        ax.axvline(0, color='#16a34a', lw=.8)
        ax.axhline(0, color='#cccccc', lw=.7)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Independent April 9 families checked against held-out raw responses', fontsize=16)
    fig.supxlabel('Time from lick-bout onset (s)', y=.075)
    fig.supylabel('Baseline-relative response / fixed neuron scale')
    fig.text(.5, .02, 'Family assignment uses visible bins only; the black curves average hidden bins from validation trials.\n'
             'Neuron–trial assignments may change throughout the recording. Template fitting uses training trials only.', ha='center', fontsize=10)
    fig.tight_layout(rect=[.02, .1, 1, .96])
    fig.savefig(output / 'independent_templates_observed.png', dpi=cfg.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    task = tables['task_decoding'].query('representation == "Raw responses"')
    for ax, target, title in zip(axes[0], ['choice', 'outcome', 'condition'], ['Choice', 'Reward / omission', 'Choice × outcome']):
        for name, color in COLORS.items():
            rows = task[(task.run == name) & (task.target == target) & task.dictionary.eq('New families')].sort_values('families')
            ax.plot(rows.families, 100 * rows.balanced_accuracy, 'o-', color=color, label=name)
        baseline = task[(task.target == target) & task.dictionary.eq('December 10')].balanced_accuracy.iloc[0]
        ax.axhline(100 * baseline, color='#555555', ls='--', label='Fixed December families')
        ax.set(title=title, ylabel='Validation balanced accuracy (%)', xlabel='Number of response families')
        ax.legend(fontsize=8)
    for name, color in COLORS.items():
        rows = tables['template_scores']
        rows = rows[(rows.run == name) & rows.dictionary.eq('New families')].sort_values('families')
        axes[1, 0].plot(rows.families, rows.hidden_mse, 'o-', color=color, label=name)
        stability = tables['bootstrap_stability'].query('run == @name').groupby('families')
        med = stability.shape_correlation.median()
        axes[1, 1].plot(med.index, med, 'o-', color=color, label=name)
        low = stability.shape_correlation.quantile(.1)
        axes[1, 1].fill_between(med.index, low, med, color=color, alpha=.12)
        relative = stability.relative_rmse.median()
        axes[1, 2].plot(relative.index, relative, 'o-', color=color, label=name)
    old_error = tables['template_scores'].query('dictionary == "December 10"').hidden_mse.iloc[0]
    axes[1, 0].axhline(old_error, color='#555555', ls='--', label='Fixed December families')
    axes[1, 0].set(title='Raw hidden-bin template approximation', ylabel='Normalized MSE · lower is better')
    axes[1, 1].set(title='Shape stability after time-block resampling', ylabel='Matched-template r · median (band to 10th percentile)', ylim=(0, 1.02))
    axes[1, 2].set(title='Full-curve stability after resampling', ylabel='Relative RMSE · median · lower is better')
    for ax in axes[1]:
        ax.set_xlabel('Number of response families')
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xticks(list(cfg.response_counts))
        ax.grid(alpha=.15)
    fig.suptitle('April 9 · Is six the most useful number of response families?', fontsize=17)
    fig.text(.5, .025, 'Same validation trials for every comparison. Task readouts use each neuron’s raw-response family, with fixed ridge regularization.\n'
             'Both clustering stages are refitted in each of 30 recording-time-block resamples; model weights are fixed during resampling.\n'
             'Validation also selects the neural checkpoint: these curves guide model selection, not an untouched final-test claim.', ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .105, 1, .95])
    fig.savefig(output / 'response_family_count_comparison.png', dpi=cfg.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for name, path in cfg.runs.items():
        history = pd.read_csv(Path(path) / 'training_history.csv')
        best = history.loc[history.validation_diagnostic_mse.idxmin()]
        color = COLORS[name]
        axes[0].plot(history.epoch, history.diagnostic_mse, color=color, ls='--', alpha=.7, label=f'{name}: training')
        axes[0].plot(history.epoch, history.validation_diagnostic_mse, color=color, label=f'{name}: validation')
        axes[0].scatter(best.epoch, best.validation_diagnostic_mse, color=color)
        axes[1].plot(history.epoch, history.validation_trial_variation_r2, color=color, label=name)
        axes[2].plot(history.epoch, history.validation_infrequent_trial_variation_r2, color=color, label=name)
    axes[0].set(title='Reconstruction error · best checkpoint marked', ylabel='Normalized hidden-bin MSE')
    axes[1].set(title='Validation trial-to-trial variation', ylabel='Median neuron R² versus training mean')
    axes[2].set(title='Infrequent-response neurons', ylabel='Median neuron R² versus training mean')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.suptitle('April 9 · Adapted neuron parameters versus an independently trained model', fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(output / 'training_comparison.png', dpi=cfg.dpi)
    plt.close(fig)

    reconstruction = tables['reconstruction'].round(4).to_html(index=False)
    matched = tables['matched_templates'].round(3).to_html(index=False)
    score_table = tables['task_decoding'].query('families == 6 and representation == "Raw responses"').round(3).to_html(index=False)
    links = ''.join(f'<li><a href="../{Path(path).name}/validation/index.html">{name}: reconstruction figures for every epoch</a></li>' for name, path in cfg.runs.items())
    (output / 'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>April 9 response-family reproducibility</title>
<style>body{{font:16px system-ui;max-width:1450px;margin:30px auto;padding:20px}}img{{width:100%}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:6px}}</style>
<h1>April 9 response-family reproducibility</h1><p>332 CP/ACB units. Matched distributed training/validation split and diagnostic masks.
Adapted: fresh neuron embeddings with all shared December 10 weights frozen. Independent: all parameters trained from a new random initialization.
Both retain reconstruction-aware geometry for identities and trial states, with 100 epochs and validation checkpoint selection.</p>
<img src="training_comparison.png">{reconstruction}<ul>{links}</ul>
<img src="cross_session_response_templates.png"><img src="all_template_similarities.png">{matched}
<img src="independent_templates_observed.png"><img src="response_family_count_comparison.png">{score_table}
<p>Clustering uses training predictions only. Six trial-latent contexts are fitted separately within each April 9 model; neuron-by-context
mean predicted curves are then clustered with K=3–9. No task labels or December templates define these clusters.
The trial-context count is held at six; this analysis does not establish an optimal context count.
K=6 templates are compared to December 10 only after discovery. The overlay shows the highest shape-correlation match for each December
curve, allowing the same April family to appear more than once. The full similarity matrix exposes every pairing. The numerical matching table
also provides a one-to-one minimum squared-distance assignment, with amplitude retained; that assignment does not claim every family replicated.</p>
<p>Thirty recording-time-block bootstrap draws repeat both clustering stages with the neural model fixed. No same-neuron stable membership
is assumed. Bootstrap stability is conditional on these trained models; there is one neural training seed per model, not a multi-seed training replication.</p>
<p>Raw hidden-bin checks assign each validation neuron/trial to a template using only visible bins. Held-out raw observations are then averaged
over hidden bins. Task decoding separately uses all observed bins in the response window to assign families, then fits a linear ridge task decoder
on training trials and evaluates the distributed validation blocks. Task labels never define the templates. All decoding is retrospective.</p>
<p>All task-decoding comparisons use the same 63 validation trials, not the prior 428-trial five-fold analysis.
The neural checkpoint was selected on these trials using reconstruction error. Family-count and decoding comparisons are validation analyses;
selecting K from these results requires a further independent test before claiming a final generalization score.</p>
<p>Tables: <a href="task_decoding.csv">decoding</a>, <a href="task_uncertainty.csv">paired time-block intervals</a>,
<a href="bootstrap_stability.csv">template stability</a>, <a href="response_templates.csv">templates and observed curves</a>,
<a href="template_scores.csv">hidden-bin template errors</a>.</p>''')
