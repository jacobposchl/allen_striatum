"""Compact PCA and model-selection figures for joint electrophysiology features."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw_overview(frame, loadings, variance, cfg, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    panels = [('label', 'Cell label', {'D1': '#d17b31', 'D2': '#347eb8'}),
              ('animal', 'Animal', None), ('region', 'Region', {'CP': '#788b9e', 'ACB': '#ae688d'}),
              ('sorting', 'Sorting label', {'sua': '#3c8c76', 'mua': '#a9afb5'}),
              ('cluster', 'Mixture components', dict(zip(sorted(frame.cluster.unique()),
                                                        ['#79619c', '#36958c', '#bc9461', '#767676', '#b96c8e', '#6c8aa7'])))]
    for ax, (column, title, palette) in zip(axes.flat, panels):
        groups = sorted(frame[column].unique())
        palette = palette or dict(zip(groups, plt.get_cmap('tab10').colors))
        for group in groups:
            part = frame.loc[frame[column].eq(group)]
            ax.scatter(part.PC1, part.PC2, s=24, color=palette[group], alpha=.85,
                       linewidths=.3, edgecolors='white', label=f'{group} (n={len(part)})')
        ax.set(xlabel=f'PC1 ({variance[0]:.0%})', ylabel=f'PC2 ({variance[1]:.0%})', title=title)
        ax.grid(alpha=.12)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8, loc='best', ncol=2 if len(groups)>3 else 1)
    ax = axes[1, 2]
    shown = loadings.iloc[:, :min(3, len(loadings.columns))]
    lim = max(.5, abs(shown.to_numpy()).max())
    im = ax.imshow(shown, cmap='RdBu_r', vmin=-lim, vmax=lim, aspect='auto')
    ax.set(xticks=np.arange(shown.shape[1]), xticklabels=shown.columns,
           yticks=np.arange(len(shown)), yticklabels=[cfg.features[name].title for name in shown.index],
           title='Feature weights')
    ax.tick_params(axis='y', labelsize=8)
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            ax.text(j, i, f'{shown.iloc[i,j]:.2f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(shown.iloc[i,j])>.65*lim else '#222222')
    fig.colorbar(im, ax=ax, fraction=.04, pad=.02)
    fig.savefig(output/'waveform_spiking_pca.png', dpi=200)
    plt.close(fig)


def draw_diagnostics(frame, standardized, candidates, variance, stability, cfg, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
    x = np.arange(1, len(variance)+1)
    axes[0].bar(x, variance*100, color='#8498aa')
    axes[0].plot(x, np.cumsum(variance)*100, 'o-', color='#3e5363', ms=4)
    axes[0].set(xlabel='Principal component', ylabel='Variance explained (%)', xticks=x,
                title='Individual and cumulative variance', ylim=(0, 100))
    axes[1].plot(candidates.components, candidates.bic-candidates.bic.min(), 'o-', color='#735387')
    axes[1].set(xlabel='Mixture components', ylabel='BIC above best model',
                xticks=candidates.components, title='Model selection · lower is better')
    profiles = standardized.groupby(frame.cluster).mean()
    im = axes[2].imshow(profiles.T, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    axes[2].set(xticks=np.arange(len(profiles)), xticklabels=profiles.index,
                yticks=np.arange(len(profiles.columns)),
                yticklabels=[cfg.features[name].title for name in profiles.columns],
                xlabel='Mixture component', title='Mean standardized features')
    axes[2].tick_params(axis='y', labelsize=8)
    fig.colorbar(im, ax=axes[2], fraction=.04, pad=.02, label='z-score')
    for ax in axes[:2]:
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)
    fig.savefig(output/'waveform_spiking_diagnostics.png', dpi=200)
    plt.close(fig)
