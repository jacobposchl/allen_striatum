"""Compact scientific figures for trial shapes, repertoires, and transitions."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable


def draw(output, times, centers, shapes, labels, meta, table, matrix, expected,
         selection, null_effective, null_stay, shuffle_stay, train_p):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    k = len(centers)
    colors = plt.get_cmap('tab10')(np.linspace(0, 1, max(k, 10)))[:k]
    if k == 2:
        from matplotlib.colors import to_rgba
        colors = np.array([to_rgba('#765a9e'), to_rgba('#3b8d80')])
    scale = np.sqrt(len(times))
    ncols = min(k, 4)
    fig, axes = plt.subplots(int(np.ceil(k/ncols)), ncols, figsize=(3*ncols, 2.6*np.ceil(k/ncols)),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for i, ax in enumerate(axes.ravel()):
        if i >= k:
            ax.remove()
            continue
        member = shapes[labels == i]*scale
        lower, median, upper = np.quantile(member, [.1, .5, .9], axis=0)
        ax.fill_between(times, lower, upper, color=colors[i], alpha=.16)
        ax.plot(times, member.mean(axis=0), color=colors[i], lw=1.5)
        ax.axvline(0, lw=.6, color='.5', ls=':')
        ax.axhline(0, lw=.6, color='.6')
        ax.set(title=f'Shape {i+1} · {100*np.mean(labels == i):.1f}% of trials', xlabel='Time from go cue (s)')
        ax.grid(alpha=.12)
        if i % ncols == 0:
            ax.set_ylabel('Normalized response')
    fig.savefig(output/'response_shapes.png', dpi=180)
    plt.close(fig)

    p = table[[f'shape_{i+1}_fraction' for i in range(k)]].to_numpy()
    order = np.argsort(p[:, -1])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    im = axes[0].imshow(p[order], aspect='auto', vmin=0, vmax=1, cmap='magma', interpolation='nearest')
    axes[0].set(xlabel='Shape', ylabel='Neurons, sorted by shape preference', title='Each neuron’s repertoire',
                xticks=np.arange(k), xticklabels=np.arange(1, k+1))
    fig.colorbar(im, ax=axes[0], label='Fraction of test trials', shrink=.8)
    axes[1].hist(table.dominant_fraction, bins=np.linspace(0, 1, 21), color='#507e76', alpha=.8)
    axes[1].axvline(.8, color='.4', ls=':', lw=1)
    axes[1].set(xlabel='Fraction in the most-used shape', ylabel='Number of neurons', title='One shape or several?')
    axes[1].grid(axis='y', alpha=.15)
    axes[2].scatter(null_effective.mean(axis=0), table.effective_shapes, s=11, alpha=.5, color='#507e76', linewidths=0)
    axes[2].plot([1, k], [1, k], color='.4', ls='--', lw=1)
    axes[2].set(xlabel='Fixed-shape noise control', ylabel='Observed effective number of shapes',
                title='Variability beyond spike noise', xlim=(.95, k+.05), ylim=(.95, k+.05))
    axes[2].grid(alpha=.15)
    fig.savefig(output/'neuron_repertoires.png', dpi=180)
    plt.close(fig)

    probability = matrix/np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    enrichment = matrix/np.maximum(expected, 1e-9)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
    for ax, data, title, cmap, lo, hi in [
        (axes[0], probability, 'Next-trial shape probability', 'Blues', 0, 1),
        (axes[1], enrichment, 'Relative to shuffled trial order', 'RdBu_r', .7, 1.3)]:
        im = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi)
        ax.set(title=title, xlabel='Next shape', ylabel='Current shape',
               xticks=np.arange(k), yticks=np.arange(k), xticklabels=np.arange(1, k+1), yticklabels=np.arange(1, k+1))
        if k <= 8:
            for a in range(k):
                for b in range(k):
                    ax.text(b, a, f'{data[a,b]:.2f}', ha='center', va='center', fontsize=9)
        fig.colorbar(im, ax=ax, shrink=.75)
    values = [np.trace(matrix)/matrix.sum(), shuffle_stay.mean(), null_stay.mean()]
    axes[2].bar(np.arange(3), np.array(values)*100, color=['#507e76', '.65', '#ab8e69'])
    for j, value in enumerate(values):
        axes[2].text(j, value*100+1, f'{100*value:.1f}%', ha='center')
    axes[2].set(xticks=np.arange(3), xticklabels=['Observed', 'Trial order\nshuffled', 'Fixed shape\n+ spike noise'],
                ylabel='Consecutive trials with same shape (%)', title='Persistence', ylim=(0, 100))
    axes[2].grid(axis='y', alpha=.15)
    fig.savefig(output/'shape_transitions.png', dpi=180)
    plt.close(fig)

    # Examples selected by repertoire statistics, not by how attractive their traces look.
    excess = table.effective_shapes-table.fixed_shape_null_effective_mean
    selected = [int((table.dominant_fraction-.9).abs().idxmin()),
                int((table.dominant_fraction-table.dominant_fraction.median()).abs().idxmin()),
                int(excess.idxmax())]
    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharex=True, layout='constrained')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=colors[i], label=f'Shape {i+1}') for i in range(k)]+
               [Patch(color='.8', label='Unresolved')], loc='outside upper center', ncols=k+1, frameon=False)
    for ax, index in zip(axes, selected):
        rows = np.flatnonzero(meta.unit_index.to_numpy() == index)
        im = ax.imshow(shapes[rows]*scale, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                       extent=[times[0], times[-1], len(rows)+.5, .5], interpolation='nearest')
        ax.set(title=f'Neuron {index} · dominant {table.dominant_fraction.iloc[index]:.0%}',
               xlabel='Time from go cue (s)', ylabel='Test trials in order')
        ax.axvline(0, color='.3', lw=.6, ls=':')
        divider = make_axes_locatable(ax)
        stripe = divider.append_axes('right', size='5%', pad=.05)
        stripe.imshow((labels[rows]+1)[:, None], aspect='auto', cmap=ListedColormap(np.vstack(([.8,.8,.8,1], colors))),
                      vmin=0, vmax=k, interpolation='nearest')
        stripe.set(xticks=[], yticks=[])
    fig.colorbar(im, ax=axes, shrink=.8, label='Normalized response')
    fig.savefig(output/'example_trial_sequences.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3), layout='constrained')
    ax.plot(selection.shapes, selection.validation_silhouette, 'o-', color='#507e76')
    ax.set(xlabel='Number of shape families', ylabel='Validation silhouette', xticks=selection.shapes)
    ax.grid(alpha=.15)
    fig.savefig(output/'shape_selection.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout='constrained')
    axes[0].hist(p[:, -1], bins=np.linspace(0, 1, 16), color='#507e76', alpha=.85)
    axes[0].set(xlabel=f'Fraction of trials in shape {k}', ylabel='Number of neurons', title='Distribution of neuron preferences')
    axes[1].scatter(train_p[:, -1], p[:, -1], s=10, color='#507e76', alpha=.45, linewidths=0)
    axes[1].plot([0, 1], [0, 1], color='.4', ls='--', lw=1)
    axes[1].set(xlabel=f'Training trials: shape {k} fraction', ylabel=f'Test trials: shape {k} fraction',
                title=f'Preference correlation: {np.corrcoef(train_p[:, -1], p[:, -1])[0,1]:.2f}')
    for ax in axes:
        ax.grid(alpha=.15)
    fig.savefig(output/'neuron_preferences.png', dpi=180)
    plt.close(fig)
