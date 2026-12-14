"""Separation, refit stability, and observed response agreement across family counts."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_plots(output, cfg):
    output = Path(output)
    separation = pd.read_csv(output/'separation.csv').sort_values('k')
    stability = pd.read_csv(output/'stability.csv')
    agreement = pd.read_csv(output/'response_agreement.csv')
    agreement = agreement[agreement.activity_range.eq('all_nonflat')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
    axes[0].plot(separation.k, separation.silhouette, 'o-', color='#247e9b')
    axes[0].set(title='Separation in joint latent space', ylabel='Silhouette score')
    stability_summary = []
    for mode, label, color in [('seed', 'Random seeds', '#247e9b'), ('time_block', 'Resampled time blocks', '#c98338')]:
        selected = stability[stability['mode'].eq(mode)].groupby('k').adjusted_rand
        mean, lo, hi = selected.mean(), selected.quantile(.1), selected.quantile(.9)
        axes[1].plot(mean.index, mean, 'o-', color=color, label=label)
        axes[1].fill_between(mean.index, lo, hi, color=color, alpha=.15)
        stability_summary.extend(dict(k=k, mode=mode, mean_ari=mean[k], p10=lo[k], p90=hi[k]) for k in mean.index)
    axes[1].set(title='Assignment stability after refitting', ylabel='Adjusted Rand index', ylim=(-.05, 1.05))
    axes[1].legend(frameon=False, fontsize=9)
    for name, label, color in [('leave_trial_out', 'Exclude query trial', '#247e9b'),
                               ('leave_neuron_out', 'Exclude query neuron', '#b0558c')]:
        rows = agreement[agreement.exclusion.eq(name)].sort_values('k')
        axes[2].plot(rows.k, rows.median_neuron_r, 'o-', color=color, label=label)
        axes[2].fill_between(rows.k, rows.ci_low, rows.ci_high, color=color, alpha=.12)
        axes[2].plot(rows.k, rows.median_baseline_r, '--', color=color, alpha=.8,
                     label='Global average reference' if name == 'leave_trial_out' else None)
    axes[2].set(title='Family vs observed response shape', ylabel='Full-window Pearson r',
                ylim=(min(0, float(agreement.ci_low.min())-.02), max(.3, float(agreement.ci_high.max())+.04)))
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xlabel('Number of response families (K)')
        ax.set_xticks(list(cfg.clusters))
        ax.spines[['top', 'right']].set_visible(False)
        ax.axhline(0, color='#bbb', lw=.6)
    fig.suptitle('December 10 · K-means of joint neuron–trial representations', fontsize=16)
    fig.savefig(output/'family_count_metrics.png', dpi=cfg.dpi)
    plt.close(fig)
    pd.DataFrame(stability_summary).to_csv(output/'stability_summary.csv', index=False)
    templates = pd.read_csv(output/'family_templates.csv')
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), layout='constrained')
    vmax = max(.1, float(templates.mean_observed_z.abs().max()))
    for ax, k in zip(axes.flat, cfg.clusters):
        data = templates[templates.k.eq(k)].pivot(index='family', columns='time_s', values='mean_observed_z')
        im = ax.imshow(data, origin='upper', aspect='auto', interpolation='nearest', cmap='RdBu_r',
                       vmin=-vmax, vmax=vmax, extent=(-.5, 3, k+.5, .5))
        ax.axvline(0, color='#555', lw=.7)
        ax.set(title=f'K = {k}', yticks=np.arange(1, k+1), xticks=[0, 1, 2, 3])
    fig.colorbar(im, ax=axes, shrink=.7, label='Mean observed response (each input curve row-z-scored)')
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.supylabel('Family within each K fit')
    fig.suptitle('Observed response templates · 100-ms temporal smoothing', fontsize=16)
    fig.savefig(output/'observed_family_templates.png', dpi=cfg.dpi)
    plt.close(fig)
