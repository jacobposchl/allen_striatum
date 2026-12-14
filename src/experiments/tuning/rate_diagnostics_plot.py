"""Scientific figures for frozen NuCLR firing-rate diagnostics."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.tuning.rate_diagnostics import GROUPS


def plot_results(output, cfg):
    sessions = pd.read_csv(output / 'recording_summary.csv')
    active = pd.read_csv(output / 'active_pair_recording_summary.csv')
    gradients = pd.read_csv(output / 'gradient_recording_summary.csv').query("mode == 'train_dropout'")
    x = np.arange(3)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    panels = [
        (sessions, [('retrieval', 'All pairs'), ('chance', 'Random chance')], 'Same-neuron retrieval', 'Accuracy (%)', 100),
        (sessions, [('either_silent', 'Either view silent'), ('both_silent', 'Both views silent')], 'Sparse positive pairs', 'Pairs (%)', 100),
        (sessions, [('excess_cosine', 'Contrastive projection'), ('embedding_excess_cosine', 'Pre-projector embedding')],
         'Specificity of cross-window consistency', 'Same-neuron cosine − mean other-neuron cosine', 1),
        (gradients, [('sampled_anchor_norm_mean', 'Individual anchor (sampled)'), ('group_mean_gradient_norm', 'Mean loss of rate group')],
         'Parameter gradient magnitude', 'L2 norm (log scale)', 1),
        (gradients, [('anchor_fraction', 'Fraction of anchors'), ('contribution_along_total', 'Contribution along total gradient')],
         'Group influence on the total gradient', 'Fraction', 1),
        (gradients, [('sampled_anchor_cosine', 'Between sampled anchors'), ('previous_pair_cosine', 'Between window-pair group gradients')],
         'Gradient agreement', 'Cosine similarity', 1),
    ]
    for ax, (frame, curves, title, ylabel, scale) in zip(axes.flat, panels):
        for j, (field, label) in enumerate(curves):
            mean = frame.groupby('rate_group')[field].mean().reindex(GROUPS) * scale
            ax.plot(x, mean, '-o', label=label, color=['#0072b2', '#d55e00'][j], lw=2)
        ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=['Low: <1 Hz', 'Medium: 1–5 Hz', 'High: ≥5 Hz'])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
        if title == 'Parameter gradient magnitude':
            ax.set_yscale('log')
        ax.legend(frameon=False, fontsize=9)
    active_mean = active.groupby('rate_group').retrieval.mean().reindex(GROUPS) * 100
    axes[0, 0].plot(x, active_mean, '--o', label='Both views active', color='#009e73')
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 2].axhline(0, color='black', lw=.8)
    fig.suptitle('NuCLR 3.5-second pilot · firing-rate diagnostics across 25 recordings', fontsize=20)
    fig.text(.5, .02,
        'Rate = full eligible-recording firing rate. Curves give equal weight to recordings; retrieval first averages repeated observations per neuron.\n'
        'Up to 12 sampled pairs per recording; gradients use 2 pairs and up to 3 individual anchors per group per pair.\n'
        'Retrieval: eval mode. Gradients: checkpoint training weights, dropout enabled, float32, before clipping/Adam. No optimizer updates.',
        ha='center', fontsize=10, linespacing=1.5)
    fig.tight_layout(rect=(0, .11, 1, .95), h_pad=3)
    fig.savefig(output / 'firing_rate_diagnostics.png', dpi=int(cfg.dpi))
    plt.close(fig)

    thin = pd.read_csv(output / 'thinning_recording_summary.csv')
    keep = sorted(thin.keep_fraction.unique(), reverse=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (field, title, label, scale) in zip(axes.flat, [
        ('retrieval', 'Same-neuron retrieval', 'Accuracy (%)', 100),
        ('either_silent', 'Either view becomes silent', 'Pairs (%)', 100),
        ('excess_cosine', 'Contrastive projection specificity', 'Positive − mean negative cosine', 1),
        ('embedding_excess_cosine', 'Embedding specificity', 'Positive − mean negative cosine', 1),
    ]):
        for _, part in thin.groupby('recording'):
            values = part.set_index('keep_fraction')[field].reindex(keep)
            ax.plot(np.arange(len(keep)), values * scale, color='#888888', alpha=.25, lw=.7)
        mean = thin.groupby('keep_fraction')[field].mean().reindex(keep)
        ax.plot(np.arange(len(keep)), mean * scale, '-o', color='#0072b2', lw=2.5, label='Equal-recording mean')
        ax.set(title=title, ylabel=label, xlabel='Retained spikes (%)',
               xticks=np.arange(len(keep)), xticklabels=[f'{v * 100:g}' for v in keep])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15)
    fig.suptitle('Controlled spike thinning of high-rate neurons', fontsize=20)
    fig.text(.5, .025,
        'Same neuron and same window pair at each retention level; independent binomial thinning in both views.\n'
        'Only the selected neuron’s input spikes change; all other neurons’ input spikes remain fixed.\n'
        'Up to 3 high-rate neurons × 2 window pairs per recording, initially active in both views. Gray lines: individual recordings.',
        ha='center', fontsize=10, linespacing=1.5)
    fig.tight_layout(rect=(0, .12, 1, .95), h_pad=2)
    fig.savefig(output / 'spike_thinning_diagnostics.png', dpi=int(cfg.dpi))
    plt.close(fig)
