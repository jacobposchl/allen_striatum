"""Display neuron-specific predictive information and family-merging controls."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def plot(cfg, decoding, neurons, preferences, merges):
    output = Path(cfg.output)
    titles = dict(choice='Left / right choice', outcome='Reward / omission', condition='Choice × outcome')
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), gridspec_kw={'width_ratios': [1.25, 1]})
    for row, target in enumerate(['choice', 'outcome']):
        top = neurons[neurons.target == target].nlargest(cfg.top_neurons, 'accuracy_drop').iloc[::-1]
        ax, heat = axes[row]
        positions = np.arange(len(top))
        labels = [f'{r.unit_id} · {r.region} · {r.cell_type}' for r in top.itertuples()]
        ax.barh(positions, 100 * top.accuracy_drop, color='#426c96')
        for p, record in zip(positions, top.itertuples()):
            ax.text(100 * record.accuracy_drop + .025, p, f'{record.positive_folds}/5', va='center', fontsize=9)
        ax.set_yticks(positions, labels, fontsize=9)
        ax.set_xlim(0, max(top.accuracy_drop) * 125)
        ax.set_xlabel('Held-out balanced accuracy loss (percentage points)')
        ax.set_title(titles[target] + '\nRanked neurons; labels show positive-effect folds', fontsize=12)
        table = preferences[preferences.target == target].pivot(index='unit_id', columns='family', values='coefficient').loc[top.unit_id]
        consistency = preferences[preferences.target == target].pivot(index='unit_id', columns='family', values='positive_folds').loc[top.unit_id]
        limit = np.abs(table.to_numpy()).max()
        image = heat.imshow(table, origin='lower', aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        heat.set_yticks(positions, top.unit_id, fontsize=9)
        heat.set_xticks(range(6), [f'R{k}' for k in range(1, 7)])
        heat.set_title('Family-specific decoder preference', fontsize=12)
        for i, j in np.argwhere(np.isin(consistency.to_numpy(), [0, 5])):
            heat.text(j, i, '•', color='black', ha='center', va='center', fontsize=10)
        bar = fig.colorbar(image, ax=heat, fraction=.045, pad=.03)
        bar.set_label('← favors left     favors right →' if target == 'choice' else '← favors omission     favors reward →')
    fig.suptitle('April 9 · Which neurons and response families carry task information?', fontsize=17, y=.98)
    fig.text(.5, .025, 'Each sequence was circularly shifted within held-out blocks (40 repeats), one neuron at a time.\n'
             'Dots: preference has the same sign in all 5 fits. Weights are relative to each neuron’s training-average family.\n'
             'Rankings are exploratory; correlated neurons can share information. These are predictive contributions, not causal effects.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .1, 1, .95], h_pad=3)
    fig.savefig(output / 'important_neurons_and_families.png', dpi=decoding.dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    limit = max(1, np.abs(merges.accuracy_drop).max() * 100)
    for ax, target in zip(axes, cfg.targets):
        matrix = np.full((6, 6), np.nan)
        selected = merges[merges.target == target]
        for record in selected.itertuples():
            matrix[record.first - 1, record.second - 1] = 100 * record.accuracy_drop
        im = ax.imshow(matrix, cmap='RdBu_r', norm=TwoSlopeNorm(0, -limit, limit))
        for record in selected.itertuples():
            ax.text(record.second - 1, record.first - 1, f'{100 * record.accuracy_drop:+.1f}', ha='center', va='center', fontsize=11)
        ax.set_xticks(range(6), [f'R{k}' for k in range(1, 7)])
        ax.set_yticks(range(6), [f'R{k}' for k in range(1, 7)])
        ax.set_title(titles[target] + f'\nOriginal: {selected.original_accuracy.iloc[0]:.1%}')
    fig.suptitle('April 9 · Which response-family distinctions matter?', fontsize=17)
    fig.subplots_adjust(top=.79, bottom=.24, left=.05, right=.9, wspace=.25)
    cax = fig.add_axes([.93, .27, .014, .46])
    fig.colorbar(im, cax=cax, label='Balanced accuracy loss (percentage points)')
    fig.text(.5, .09, 'Merge each pair of families for every neuron, refit the task decoder, and test on the same held-out trials.\n'
             'Positive: distinguishing that pair helps decoding. Negative: merging improves decoding.\n'
             'All remaining families and neuron identities are retained; the neural model and response templates stay fixed.', ha='center', fontsize=11)
    fig.savefig(output / 'important_family_distinctions.png', dpi=decoding.dpi)
    plt.close(fig)
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>April 9 decoder contributions</title>
<style>body{max-width:1400px;margin:30px auto;font:17px sans-serif}img{width:100%}</style>
<h1>April 9: neuron and response-family contributions</h1>
<p>Frozen December 10 templates; raw April 9 trial responses. Same five purged contiguous folds, training-only normalization,
and ridge alpha 100 as the original decoding analysis. Current-trial choice, outcome, and their interaction only.</p>
<img src="important_neurons_and_families.png"><img src="important_family_distinctions.png">
<p>Neuron importance is the mean held-out balanced-accuracy decrease when one neuron’s categorical sequence is circularly
shifted by at least 10 positions within each test fold, over 40 shifts. All six one-hot features move together.
This disrupts alignment with behavior and with other neurons while preserving that neuron’s state frequencies and sequence
except at the wrap. Other neurons and decoder weights remain unchanged. Fold counts describe consistency, not significance.
Rankings were selected using held-out contributions and require independent replication.</p>
<p>Signed coefficients undo feature standardization and subtract the training-frequency-weighted mean for each neuron.
Positive means right choice or reward; negative means left choice or omission. They describe a fitted decoder, not causality.
Neuron redundancy may reduce individual perturbation effects.</p>
<p>Family-merging controls refit the task decoder after replacing both states in each pair with one shared category for all
neurons. This removes the distinction without breaking categorical encoding. Removing just one one-hot column would not
remove its information, since it can be inferred from the others. There is no neural-network or template retraining.</p>
<p>Numerical outputs: <a href="neuron_importance.csv">all neuron rankings</a>,
<a href="neuron_family_preferences.csv">neuron–family preferences</a>,
<a href="family_pair_merging.csv">family-merging controls</a>,
<a href="neuron_family_task_associations.csv">descriptive task associations</a>.</p>''')
