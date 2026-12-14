"""Visualize direct family-template accuracy and selected late-peaking responses."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def make_plots(output, scores, cfg):
    selected = scores[scores.exclusion.eq('leave_neuron_out')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout='constrained')
    for ax, metric, title, ylabel in zip(axes[:2], ['r', 'r2'],
            ['Aligned response-shape correlation', 'Direct family-template fit'], ['Pearson r', 'Shape R²']):
        data = selected[selected.metric.eq(metric) & selected.stratum.eq('all_nonflat')].sort_values('k')
        baseline = data[data.k.eq(1)].median_neuron_score.iloc[0]
        data = data[data.k.gt(1)]
        ax.plot(data.k, data.median_neuron_score, 'o-', color='#247e9b')
        ax.fill_between(data.k, data.ci_low, data.ci_high, color='#247e9b', alpha=.15)
        ax.axhline(baseline, ls='--', color='#777', label='One global template')
        ax.set(title=title, ylabel=ylabel)
        ax.legend(frameon=False, fontsize=9)
    for stratum, label, color in [('peak_at_or_before_1s', 'Observed peak ≤1 s', '#247e9b'),
                                  ('peak_after_1s', 'Observed peak >1 s', '#bd633c')]:
        data = selected[selected.metric.eq('r2') & selected.stratum.eq(stratum) & selected.k.gt(1)].sort_values('k')
        axes[2].plot(data.k, data.median_neuron_score, 'o-', color=color, label=label)
        axes[2].fill_between(data.k, data.ci_low, data.ci_high, color=color, alpha=.12)
    axes[2].set(title='Does the template capture late responses?', ylabel='Shape R² · entire −0.5 to +3 s window')
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.axhline(0, color='#aaa', lw=.8)
        ax.set_xlabel('Number of families (K)')
        ax.set_xticks(list(cfg.clusters))
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('December 10 · Observed responses vs assigned family templates', fontsize=16)
    fig.savefig(output/'response_family_r_squared.png', dpi=cfg.dpi)
    plt.close(fig)


def plot_late_examples(output, shapes, predictions, labels, eligible, assignments, scores, cfg):
    rng = np.random.default_rng(cfg.seed)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout='constrained')
    rows = []
    for family in range(3):
        choices = np.flatnonzero(eligible & (labels == family))
        chosen = rng.choice(choices, min(8, len(choices)), replace=False)
        chosen = chosen[np.argsort(shapes[chosen].argmax(1))]
        for column, values in enumerate([shapes, predictions]):
            ax = axes[family, column]
            im = ax.imshow(values[chosen], aspect='auto', interpolation='nearest', cmap='RdBu_r',
                vmin=-3, vmax=3, extent=(-.5, 3, len(chosen)-.5, -.5))
            ax.axvline(0, color='#555', lw=.7)
            ax.axvline(1, color='#555', lw=.7, ls='--')
            ax.set_title(f'Family {family+1} · '+('Observed' if column == 0 else 'Assigned template'))
            ax.set_yticks(np.arange(len(chosen)))
            ax.set_yticklabels([f'U{assignments.iloc[i].unit_id} · T{assignments.iloc[i].stored_trial_index+1}' for i in chosen] if column == 0 else [])
        rows.extend(dict(family=family+1, unit_id=int(assignments.iloc[i].unit_id),
            stored_trial_index=int(assignments.iloc[i].stored_trial_index), r=float(scores['r'][i]), r2=float(scores['r2'][i])) for i in chosen)
    fig.colorbar(im, ax=axes, shrink=.8, label='Normalized response (z-score)', extend='both')
    fig.supxlabel('Time from lick-bout onset (s)')
    fig.suptitle('K = 3 · Late-peaking responses and their assigned templates\nRandom examples with >5 spikes and observed peak after 1 s', fontsize=14)
    fig.savefig(output/'k3_late_response_examples.png', dpi=cfg.dpi)
    plt.close(fig)
    return rows
