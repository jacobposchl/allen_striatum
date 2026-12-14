"""Markov-style diagrams of observed, equal-neuron timing-state transitions."""
from pathlib import Path

import numpy as np
import pandas as pd

STATES = ['Before', 'Near', 'After']
COLORS = ['#2874ac', '#248c43', '#d7524d']


def transition_summary(source):
    table = pd.read_csv(source / 'neuron_transition_probabilities.csv')
    units = pd.read_csv(source / 'neuron_clusters.csv')
    table = table.loc[table.cluster > 0].copy()
    if table.duplicated(['unit_id', 'event', 'from_state', 'to_state']).any():
        raise ValueError('Duplicate transition estimates.')
    # Reconstruct counts from saved sequences, including original-trial adjacency.
    for event in ['onset', 'offset']:
        sequence = pd.read_csv(source / f'{event}_state_sequences.csv', index_col='unit_id')
        adjacent = np.diff(sequence.columns.astype(int)) == 1
        for row in table.loc[table.event == event].itertuples():
            values = sequence.loc[row.unit_id].to_numpy()
            count = np.sum(adjacent & (values[:-1] == row.from_state[0]) & (values[1:] == row.to_state[0]))
            if count != row.count:
                raise ValueError(f'Saved transition count differs for {row.unit_id}, {event}.')
    denominators = table.groupby(['unit_id', 'event', 'from_state'])['count'].transform('sum')
    np.testing.assert_allclose(table.probability, table['count'] / denominators.replace(0, np.nan), equal_nan=True)
    summary = table.groupby(['cluster', 'event', 'from_state', 'to_state'], as_index=False).agg(
        probability=('probability', 'mean'), contributing_neurons=('probability', 'count'),
        transition_count=('count', 'sum'))
    for _, rows in summary.groupby(['cluster', 'event', 'from_state']):
        np.testing.assert_allclose(rows.probability.sum(), 1)
    return summary, units


def draw_chain(ax, matrix):
    from matplotlib.patches import Circle, FancyArrowPatch
    from matplotlib.path import Path as DrawingPath

    positions = np.array([[-1.03, -.43], [0, .88], [1.03, -.43]])
    radius = .29
    for i, start in enumerate(positions):
        for j, end in enumerate(positions):
            probability = matrix[i, j]
            if not np.isfinite(probability):
                continue
            if i == j:
                outward = start / np.linalg.norm(start)
                tangent = np.array([-outward[1], outward[0]])
                p0 = start + radius * (.60 * outward + .80 * tangent)
                p3 = start + radius * (.60 * outward - .80 * tangent)
                p1 = start + .93 * outward + .57 * tangent
                p2 = start + .93 * outward - .57 * tangent
                path = DrawingPath([p0, p1, p2, p3], [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 3)
                label_position = start + .87 * outward
                label = f'{probability:.0%}\nstay'
            else:
                direction = (end - start) / np.linalg.norm(end - start)
                normal = np.array([-direction[1], direction[0]])
                control = (start + end) / 2 + .42 * normal
                p0 = start + radius * (control - start) / np.linalg.norm(control - start)
                p2 = end + radius * (control - end) / np.linalg.norm(control - end)
                path = DrawingPath([p0, control, p2], [DrawingPath.MOVETO, DrawingPath.CURVE3, DrawingPath.CURVE3])
                label_position = .25 * p0 + .5 * control + .25 * p2
                label = f'{probability:.0%}'
            arrow = FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=13,
                                    linewidth=.8 + 6 * probability, color=COLORS[i],
                                    alpha=.85, zorder=1)
            ax.add_patch(arrow)
            ax.text(*label_position, label, ha='center', va='center', fontsize=11,
                    color=COLORS[i], fontweight='semibold', zorder=4,
                    bbox=dict(boxstyle='round,pad=.16', facecolor='white', edgecolor='none', alpha=.97))
    for i, position in enumerate(positions):
        ax.add_patch(Circle(position, radius, facecolor=COLORS[i], edgecolor='white', lw=2, zorder=3))
        ax.text(*position, STATES[i], color='white', ha='center', va='center', fontsize=12,
                fontweight='semibold', zorder=4)
    ax.set(xlim=(-2.03, 2.03), ylim=(-1.35, 1.99), aspect='equal')
    ax.set_axis_off()


def run(source, output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source = Path(source)
    output = Path(output) if output else source / 'markov_diagrams'
    output.mkdir(parents=True, exist_ok=True)
    summary, units = transition_summary(source)
    groups = sorted(summary.cluster.unique())
    fig, axes = plt.subplots(2, len(groups), figsize=(5.25 * len(groups), 9.6), squeeze=False)
    for col, group in enumerate(groups):
        count = int((units.cluster == group).sum())
        for row, event in enumerate(['onset', 'offset']):
            part = summary.loc[(summary.cluster == group) & (summary.event == event)]
            matrix = part.pivot(index='from_state', columns='to_state', values='probability').reindex(index=STATES, columns=STATES).to_numpy()
            ax = axes[row, col]
            draw_chain(ax, matrix)
            ax.set_title(f'Cluster {group}  ·  {count} neurons', fontsize=15, loc='center', pad=5)
            if col == 0:
                ax.text(-.09, .48, f'Bout {event}', transform=ax.transAxes, rotation=90,
                        ha='center', va='center', fontsize=17, fontweight='semibold')
    fig.suptitle('December 10 · How neurons change timing between trials', fontsize=23, y=.978)
    fig.text(.52, .927, 'Observed probability of next-trial phase, given current-trial phase', ha='center', fontsize=14)
    fig.text(.52, .895, 'Before: < −100 ms     •     Near: ±100 ms     •     After: > +100 ms', ha='center', fontsize=12, color='#444444')
    fig.subplots_adjust(left=.065, right=.99, top=.84, bottom=.125, wspace=.08, hspace=.20)
    fig.text(.52, .070, 'Follow the arrowheads · Thicker arrows = higher probability · Loops = stay in the same phase', ha='center', fontsize=12)
    fig.text(.52, .038, 'Equal-neuron averages · All choices and outcomes pooled · Defined consecutive-trial pairs only', ha='center', fontsize=11, color='#555555')
    fig.text(.52, .014, 'Peak timing within ±0.5 s · No averaging across trials · Percentages rounded · Descriptive transitions, not a fitted hidden Markov model', ha='center', fontsize=10, color='#666666')
    path = output / 'cluster_state_transition_chains.png'
    fig.savefig(path, dpi=200, facecolor='white')
    plt.close(fig)
    summary.to_csv(output / 'cluster_transition_probabilities.csv', index=False)
    print('Validated saved counts against individual state sequences; all outgoing probabilities sum to 1.')
    print(summary.pivot(index=['cluster', 'event', 'from_state'], columns='to_state', values='probability').round(3).to_string())
    print(path)
