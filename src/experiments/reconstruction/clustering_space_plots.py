"""Shared-coordinate views and quantitative checks for response clustering spaces."""
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd


METHODS = ('reference', 'reconstructed', 'joint', 'observed')
NAMES = dict(reference='Existing context-averaged families', reconstructed='Individual reconstructed curves',
             joint='Joint decoder representation', observed='Individual observed curves',
             observed_visible='Observed curves · visible bins', continuous_model='Continuous model',
             training_neuron_mean='Training neuron mean', zero_change='Zero change')
SHORT = dict(reference='Existing families', reconstructed='Reconstructed', joint='Joint representation',
             observed='Observed (all bins)', observed_visible='Observed (visible bins)')
PREFIX = dict(reference='R', reconstructed='P', joint='J', observed='O', observed_visible='O')
COLORS = ['#4477aa', '#66ccee', '#228833', '#ccbb44', '#ee6677', '#aa3377']


def projection_comparison(cfg, output, assignments):
    coordinates = pd.read_csv(Path(cfg.source) / 'latent_maps/joint_coordinates.csv')
    np.testing.assert_array_equal(coordinates.unit_id, assignments.unit_id)
    np.testing.assert_array_equal(coordinates.stored_trial_index, assignments.stored_trial_index)
    rng = np.random.default_rng(cfg.seed)
    draw = rng.permutation(len(coordinates))
    variance = pd.read_csv(Path(cfg.source) / 'latent_maps/joint_pca_variance.csv').explained_variance_ratio
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for row, method in enumerate(('umap', 'pca')):
        for column, name in enumerate(METHODS):
            ax = axes[row, column]
            ax.scatter(coordinates[f'{method}_1'].to_numpy()[draw], coordinates[f'{method}_2'].to_numpy()[draw],
                       c=assignments[name].to_numpy()[draw] - 1, cmap=ListedColormap(COLORS),
                       vmin=-.5, vmax=5.5, s=.65, alpha=.65, linewidths=0, rasterized=True)
            ax.set_title(NAMES[name], fontsize=11)
            if method == 'pca':
                ax.set_xlabel(f'PC1 ({variance.iloc[0]:.1%})')
                if column == 0:
                    ax.set_ylabel(f'PC2 ({variance.iloc[1]:.1%})')
            else:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_xlabel('UMAP 1')
                if column == 0:
                    ax.set_ylabel('UMAP 2')
            ax.spines[['top', 'right']].set_visible(False)
            if row == 0:
                handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=4, color=c,
                                     label=f'{PREFIX[name]}{i + 1}') for i, c in enumerate(COLORS)]
                ax.legend(handles=handles, ncol=3, fontsize=8, loc='lower center', bbox_to_anchor=(.5, 1.09), frameon=False)
    fig.suptitle('December 10 · Where the four clusterings divide the same joint representation', fontsize=17, y=.995)
    fig.text(.5, .012, 'Same coordinates and neuron–trial points in every column. Clustering uses full dimensions, not these projections.\n'
             'New labels are ordered by response similarity to R1–R6 for display; matching colors do not establish equivalent families.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .94), h_pad=2.5)
    fig.savefig(output / 'clustering_spaces_umap_pca.png', dpi=cfg.dpi)
    plt.close(fig)


def response_shapes(cfg, output, curves, counts, hidden=False):
    names = ('reference', 'reconstructed', 'joint', 'observed_visible' if hidden else 'observed')
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    for row, name in enumerate(names):
        frame = curves[curves.method == name]
        parent = 'observed' if name == 'observed_visible' else name
        with np.load(output / 'cache' / f'{parent}_clusters.npz') as cache:
            templates = cache['curves']
        limits = []
        for k in range(1, 7):
            ax = axes[row, k - 1]
            selected = frame[frame.cluster == k]
            observed = selected.mean_hidden_observed if hidden else selected.mean_observed
            ax.plot(selected.time_s, templates[k - 1], color=COLORS[k - 1], lw=2.3, label='Training template')
            ax.plot(selected.time_s, observed, color='#222222', ls='--', lw=1.4,
                    label='Validation hidden bins' if hidden else 'Validation observed mean')
            count = counts[(counts.method == name) & (counts.cluster == k)].iloc[0]
            ax.set_title(f'{PREFIX[name]}{k} · {count.validation_fraction:.1%} of pairs', fontsize=10)
            ax.axvline(0, color='#777777', lw=.8)
            ax.axhline(0, color='#aaaaaa', lw=.6)
            ax.spines[['top', 'right']].set_visible(False)
            limits.extend([*observed.to_numpy(), *templates[k - 1]])
            if row == 3:
                ax.set_xlabel('Time from bout onset (s)', fontsize=9)
            if k == 1:
                ax.set_ylabel(SHORT[name] + '\nScaled change in rate', fontsize=10)
        low, high = np.nanmin(limits), np.nanmax(limits)
        for ax in axes[row]:
            ax.set_ylim(low - .1 * (high - low), high + .15 * (high - low))
    title = 'Do the cluster templates reproduce unseen firing?' if hidden else 'What response shapes does each clustering recover?'
    fig.suptitle('December 10 · ' + title, fontsize=17, y=.995)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(.5, .97), frameon=False)
    note = ('Assignments use the model’s masked input, or only visible response bins for the observed-curve control.\n'
            'Dashed curves use only masked bins from 79 validation trials. Solid curves were estimated on 444 training trials.') if hidden else (
            'Dashed curves are descriptive observed means on 79 validation trials; observed-curve labels use those full curves.\n'
            'Shared vertical scale within each row. Baseline-relative 100-ms rates / fixed neuron scale; amplitude is retained.')
    fig.text(.5, .012, note, ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .94))
    fig.savefig(output / ('hidden_bin_response_shapes.png' if hidden else 'response_shapes_comparison.png'), dpi=cfg.dpi)
    plt.close(fig)


def quantitative_summary(cfg, output):
    stability = pd.read_csv(output / 'bootstrap_stability.csv')
    losses = pd.read_csv(output / 'hidden_bin_metrics.csv').set_index('method')
    metrics = pd.read_csv(output / 'task_metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw=dict(width_ratios=[1, 1.1, 1.55]))
    ax = axes[0]
    arrays = [stability[stability.method == name].heldout_ari.to_numpy() for name in METHODS]
    ax.boxplot(arrays, tick_labels=[SHORT[name].replace(' ', '\n', 1) for name in METHODS], showfliers=False)
    rng = np.random.default_rng(cfg.seed)
    for k, values in enumerate(arrays):
        ax.scatter(k + 1 + rng.uniform(-.08, .08, len(values)), values, s=16, color=COLORS[k], alpha=.7)
    ax.set_ylabel('Agreement with original fit (adjusted Rand index)')
    ax.set_title(f'Stability across {cfg.block_bootstrap_repeats} time-block resamples')
    ax.set_ylim(-.05, 1.05)
    ax = axes[1]
    names = ['reference', 'reconstructed', 'joint', 'observed_visible', 'continuous_model', 'training_neuron_mean']
    for k, name in enumerate(names):
        row = losses.loc[name]
        difference = row.difference_from_reference
        ax.errorbar(difference, k, xerr=[[difference - row.difference_ci_low], [row.difference_ci_high - difference]],
                    fmt='o', color=COLORS[k], capsize=3)
    ax.set_yticks(range(len(names)), [SHORT.get(name, NAMES[name]) for name in names], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color='#aaaaaa', lw=1, ls='--')
    ax.set_xlabel('Change in masked-bin MSE vs existing families\nNegative = better; positive = worse')
    ax.set_title('Paired validation reconstruction comparison')
    ax = axes[2]
    names = ['reference', 'reconstructed', 'joint', 'observed_visible', 'observed']
    for k, name in enumerate(names):
        values = metrics[(metrics.method == name) & (metrics.features == 'neurons')].set_index('target')
        xpos = np.arange(3) + (k - 2) * .14
        y = values.loc[['choice', 'outcome', 'condition'], 'balanced_accuracy'].to_numpy()
        lo = values.loc[['choice', 'outcome', 'condition'], 'ci_low'].to_numpy()
        hi = values.loc[['choice', 'outcome', 'condition'], 'ci_high'].to_numpy()
        ax.errorbar(xpos, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)], fmt='o',
                    color=COLORS[k], capsize=2, label=SHORT[name], markersize=5)
    ax.scatter(np.arange(3), [.5, .5, .25], marker='_', s=550, color='#777777', label='Chance')
    ax.set_xticks(np.arange(3), ['Choice', 'Outcome', 'Choice × outcome'])
    ax.set_ylabel('Balanced accuracy')
    ax.set_ylim(0, 1.03)
    ax.set_title('Readout from each neuron’s cluster')
    ax.legend(fontsize=8, ncol=2, loc='lower left', frameon=False)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · Comparing six-cluster representations', fontsize=17)
    fig.text(.5, .015, '444 training / 79 validation trials. Error bars: 95% recording-time-block bootstrap intervals.\n'
             'Fixed neural checkpoint was selected using this validation set; these are conditional comparisons, not a new untouched test.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .94), w_pad=2)
    fig.savefig(output / 'clustering_comparison_summary.png', dpi=cfg.dpi)
    plt.close(fig)


def plot_results(cfg):
    output = Path(cfg.output)
    assignments = pd.read_csv(output / 'assignments.csv')
    curves = pd.read_csv(output / 'validation_response_curves.csv')
    counts = pd.read_csv(output / 'cluster_counts.csv')
    projection_comparison(cfg, output, assignments)
    response_shapes(cfg, output, curves, counts)
    response_shapes(cfg, output, curves, counts, hidden=True)
    quantitative_summary(cfg, output)
    sections = [('clustering_comparison_summary.png', 'Stability, masked-bin reconstruction, and task information'),
                ('response_shapes_comparison.png', 'Response templates and descriptive validation responses'),
                ('hidden_bin_response_shapes.png', 'Validation responses using only hidden bins'),
                ('clustering_spaces_umap_pca.png', 'Four assignments on the same UMAP and PCA coordinates')]
    method = ('Each new K-means fit uses the same 141,192 training neuron–trial pairs, with six clusters. '
              'Reconstructed and observed curves use 35 baseline-relative 100-ms firing-rate bins, divided by the same '
              'training-derived neuron scale. There is no per-curve z-score. The joint representation uses its original '
              '256 dimensions without whitening. The reference is the existing two-stage context-averaged dictionary. '
              'Clustering is unsupervised; choice/outcome labels enter only the linear readout. New labels are matched '
              'to reference response templates only to order colors, not to fit the clusters.')
    validation = ('All clustering and ridge classifiers fit 444 training trials. Evaluation uses 79 distributed validation '
                  'trials, with the neural model fixed. Its checkpoint was previously selected on these same validation '
                  'trials. Stability resamples the 10 recording-time blocks, retains all neurons together, refits clustering '
                  'from scratch, and measures assignments on the same validation points. This tests reproducibility of '
                  'neuron–trial assignments, not whether a neuron stays in one family throughout the recording. '
                  'Twenty clustering resamples give an exploratory stability assessment, conditional on one model.')
    masking = ('For raw observed curves, all-bin labels describe direct clustering of the entire response. A separate '
               'visible-bin assignment control uses only the same unmasked bins seen by the neural model. Only that '
               'control enters masked-bin prediction scores. Task results show both. The neural model additionally '
               'has population and bout-event inputs; this is a comparison of useful representations, not an equal-input '
               'test of model architecture. The task readout uses alpha=100, chosen before this comparison. '
               'Confidence intervals resample time blocks jointly and do not include neural-model refitting uncertainty.')
    html = '<!doctype html><meta charset="utf-8"><title>December 10 clustering comparison</title>'
    html += '<style>body{font:17px system-ui;max-width:1600px;margin:35px auto;padding:0 25px;color:#222}img{width:100%}p{max-width:1100px;line-height:1.55}h2{margin-top:45px}</style>'
    html += '<h1>December 10 · Comparing clustering spaces</h1>'
    stability = pd.read_csv(output / 'bootstrap_stability.csv').groupby('method').heldout_ari.median()
    task = pd.read_csv(output / 'task_metrics.csv')
    task = task[task.features.eq('neurons')].pivot(index='method', columns='target', values='balanced_accuracy')
    table = task.loc[list(METHODS), ['choice', 'outcome', 'condition']].map(lambda value: f'{value:.1%}')
    table.columns = ['Choice', 'Outcome', 'Choice × outcome']
    table['Median stability ARI'] = [f'{stability[name]:.2f}' for name in METHODS]
    table.index = [NAMES[name] for name in METHODS]
    html += '<p>Individual reconstructed-curve clustering is the strongest next candidate for response families in this comparison. '
    html += 'It exposes a sustained-suppression response and improves median assignment stability relative to the existing dictionary. '
    html += 'Its task-readout point estimates improve, but their paired confidence intervals versus the existing families include zero.</p>'
    html += table.to_html(border=0)
    html += '<p>Joint-space clusters separate two large groups with nearly flat mean firing responses and have higher masked-bin error. '
    html += 'Direct observed-curve clusters are the most reproducible here and retain task information, but their templates predict '
    html += 'unseen firing less accurately. Stability, response prediction, and task decoding answer different questions.</p>'
    html += '<p>The rare reconstructed family P6 contains only 0.9% of validation neuron–trial pairs, with median resampling '
    html += 'membership overlap of 0.38. Do not treat every new family as equally established. Six was fixed for comparison; '
    html += 'this analysis does not establish six discrete biological response types. Original R1–R6 outputs are unchanged.</p>'
    html += '<h2>How this comparison was performed</h2>'
    html += ''.join(f'<p>{escape(p)}</p>' for p in (method, validation, masking))
    for file, title in sections:
        html += f'<h2>{escape(title)}</h2><a href="{file}"><img src="{file}"></a>'
    html += '<h2>Numerical results</h2>'
    for file in ('task_metrics.csv', 'hidden_bin_metrics.csv', 'bootstrap_stability.csv',
                 'bootstrap_cluster_stability.csv', 'between_method_agreement.csv', 'cluster_counts.csv'):
        html += f'<p><a href="{file}">{file}</a></p>'
    (output / 'index.html').write_text(html)
