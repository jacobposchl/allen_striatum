"""Matrix recurrence effects and a trial example selected without looking at matrix agreement."""
import numpy as np
import pandas as pd

from src.experiments.forecasting.neuron_geometry_recurrence import METRICS, graphs

LABELS = ['Trained\nsame neurons', 'Trained\nseparate halves', 'Untrained\nsame neurons',
          'Untrained\nseparate halves', 'Rate + speed\nsame neurons', 'Rate + speed\nseparate halves']
METHODS = ['trained_same', 'trained_separate', 'untrained_same', 'untrained_separate',
           'rate_speed_same', 'rate_speed_separate']
COLORS = ['#167dab', '#21528c', '#a1a7ae', '#707880', '#6aaa80', '#38845a']
TITLES = ['Entrywise distance-matrix change', 'Pattern difference\n(mean/scale removed)',
          'Pattern of changes from training mean\n(mean/scale removed)']


def plot_results(table, units, summary, selectors, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for row, scope in enumerate(['test_to_train', 'all_trials']):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            subset = summary.loc[summary.scope.eq(scope) & summary.metric.eq(metric) & summary.phase.eq('both')].set_index('method')
            for i, method in enumerate(METHODS):
                item = subset.loc[method]
                ax.plot([i, i], [100*item.ci_low, 100*item.ci_high], color=COLORS[i], lw=2)
                ax.scatter(i, 100*item.reduction, color=COLORS[i], s=40, zorder=3)
                ax.annotate(f'{100*item.reduction:.1f}%', (i, 100*item.reduction), xytext=(0, 8),
                            textcoords='offset points', ha='center', fontsize=8)
            ax.axhline(0, color='#555', ls='--', lw=1)
            ax.set_xticks(range(len(METHODS)), LABELS, rotation=30, ha='right', fontsize=8)
            ax.set(title=TITLES[col] + ('\n88 test queries → training references' if row == 0
                                       else '\nAll 523 trials · descriptive'), ylabel='Less difference than matched random (%)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.margins(y=.25)
    fig.suptitle('Do similar population states repeat neuron-to-neuron embedding structure?\n'
                 'Dec 10 · k = 10 · references 2–10 min away · random matched by direction and 1-min lag bins\n'
                 'Positive = more similar matrices · pointwise 95% query-block intervals', fontsize=14)
    fig.savefig(output / 'neuron_matrix_recurrence.png', dpi=180, facecolor='white')
    plt.close(fig)

    # Select a central test trial by time, before inspecting any target matrices.
    query, neighbors, weights, eligible, bins = graphs(table, selectors['trained_half_0'], 'test_to_train', cfg)
    row = np.argmin(abs(table.goCue_start_time.to_numpy()[query] - np.median(table.goCue_start_time.to_numpy()[query])))
    anchor = query[row]
    similar = neighbors[row, 0]
    pool = np.flatnonzero(eligible[row] & (bins[row] == bins[row, similar]))
    random = np.random.default_rng(cfg.seed).choice(pool)
    chosen = [anchor, similar, random]
    with np.load(output / 'cache/trained_half_1.npz') as cache:
        embeddings = cache['embedding'].astype(float)
        unit_indices = cache['unit_indices']
    with np.load(output / 'cache/behavior_controls.npz') as control:
        silent_counts = (control['rates'][:, :, unit_indices] == 0).sum(-1)
    embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True)
    matrices = 1 - embeddings @ embeddings.swapaxes(-1, -2)
    train_mean = matrices[table.partition.eq('train')].mean(axis=(0, 1))
    train_mean = np.maximum((train_mean + train_mean.T)/2, 0)
    np.fill_diagonal(train_mean, 0)
    order = leaves_list(linkage(squareform(train_mean, checks=False), method='average'))
    pd.DataFrame(dict(matrix_order=np.arange(len(order)), unit_index=unit_indices[order],
                      source_unit_row=units.source_unit_row.to_numpy()[unit_indices[order]])).to_csv(output / 'example_neuron_order.csv', index=False)
    examples = table.iloc[chosen][['stored_trial_index', 'goCue_start_time', 'choice', 'reward', 'partition']].copy()
    examples.insert(0, 'role', ['Query', 'Dynamic nearest', 'Matched random'])
    examples.to_csv(output / 'example_trials.csv', index=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), constrained_layout=True)
    vmax = matrices[chosen].max()
    for col, (index, title) in enumerate(zip(chosen, ['Query trial', 'Dynamic nearest trial', 'Matched random trial'])):
        trial = table.iloc[index]
        label = ('Left' if trial.choice == 0 else 'Right') + (' rewarded' if trial.reward else ' unrewarded')
        for phase in range(2):
            ax = axes[phase, col]
            values = matrices[index, phase][np.ix_(order, order)]
            plot = ax.imshow(values, cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest')
            ax.set(title=f'{title} · #{int(trial.stored_trial_index)} · {trial.goCue_start_time/60:.1f} min\n'
                         f'{label} · {silent_counts[index, phase]} silent units',
                   xlabel='Neuron (fixed training-based order)',
                   ylabel=('Pre-cue [−1, 0) s' if phase == 0 else 'Post-cue [0, 1) s') + '\nNeuron')
    fig.colorbar(plot, ax=axes, label='Cosine distance between neuron embeddings', shrink=.7)
    fig.suptitle('Example: one neuron half selects the trials; the other supplies these matrices\n'
                 '157 target units · fixed unit order/color scale · silent units have identical embeddings\n'
                 'Query selected by middle test time, without looking at matrix agreement', fontsize=13)
    fig.savefig(output / 'example_neuron_distance_matrices.png', dpi=180, facecolor='white')
    plt.close(fig)
