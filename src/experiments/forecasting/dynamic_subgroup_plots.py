"""Held-out subgroup state specificity and membership examples."""
from pathlib import Path

import numpy as np
import pandas as pd


def plot_results(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    groups = pd.read_csv(output/'groups.csv')
    effects = pd.read_csv(output/'state_specificity.csv')
    recurrence = pd.read_csv(output/'neighbor_recurrence.csv')
    traces = pd.read_csv(output/'trial_group_separation.csv')
    trained = groups.loc[groups.model.eq('trained')].reset_index(drop=True)
    labels = [f'Half {row.target_half} · state {row.state}\n{row.group_units} units'
              for row in trained.itertuples()]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for col, version in enumerate(['raw', 'activity_adjusted']):
        for i, row in enumerate(trained.itertuples()):
            e = effects.loc[effects.group_id.eq(row.group_id) & effects.version.eq(version)].iloc[0]
            r = recurrence.loc[recurrence.group_id.eq(row.group_id) & recurrence.version.eq(version)].iloc[0]
            color = '#237ba1' if row.target_half == 1 else '#ae743f'
            axes[0, col].plot([i, i], [e.ci_low, e.ci_high], color=color, lw=2)
            axes[0, col].scatter(i, e.state_effect, color=color, s=35)
            axes[0, col].annotate(f'q={e.state_shift_q_bh:.2f}', (i, e.state_effect),
                                  xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
            axes[1, col].plot([i, i], [100*r.ci_low, 100*r.ci_high], color=color, lw=2)
            axes[1, col].scatter(i, 100*r.difference_reduction, color=color, s=35)
            axes[1, col].annotate(f'q={r.neighbor_shift_q_bh:.2f}', (i, 100*r.difference_reduction),
                                  xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
        for row in range(2):
            axes[row, col].set_xticks(range(len(trained)), labels, rotation=40, ha='right', fontsize=8)
            axes[row, col].axhline(0, color='#555', ls='--', lw=1)
            axes[row, col].spines[['top', 'right']].set_visible(False)
            axes[row, col].margins(y=.25)
        axes[0, col].set(title='Raw group separation' if version == 'raw' else 'After training-only rate/silence adjustment',
                         ylabel='Preferred-state minus nearby other-state separation')
        axes[1, col].set(title='Same fixed groups · continuous dynamic-neighbor comparison',
                         ylabel='Less difference than time-matched random (%)')
    fig.suptitle('December 10 · do neuron subgroups recur in similar population states?\n'
                 'Groups discovered on training trials, selected on probe trials, evaluated on test trials\n'
                 'Separate selector/target neurons · 95% query-block intervals · q: local rotations, BH across 64 tests', fontsize=13)
    fig.savefig(output/'subgroup_recurrence.png', dpi=180, facecolor='white')
    plt.close(fig)

    # One example from each direction, selected exclusively by probe score.
    examples = trained.sort_values('probe_state_effect', ascending=False).groupby('selector_half', sort=True).head(1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for row, group in enumerate(examples.itertuples()):
        data = traces.loc[traces.group_id.eq(group.group_id) & traces.partition.eq('test')].copy()
        state = data.state.eq(group.state)
        for col, feature in enumerate(['separation', 'adjusted_separation']):
            ax = axes[row, col]
            ax.scatter(data.time_s[~state]/60, data[feature][~state], color='#aab0b7', s=22, label='Other states')
            ax.scatter(data.time_s[state]/60, data[feature][state], color='#237ba1', s=35, label='Preferred state')
            ax.axhline(0, color='#777', ls='--', lw=.8)
            ax.set(xlabel='Recording time (min)', ylabel='Fixed-group separation',
                   title=f'Half {group.target_half}, state {group.state} · {group.group_units} units\n'
                         + ('Raw separation' if col == 0 else 'Rate/silence-adjusted separation'))
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=9)
    fig.suptitle('Examples selected on probe data · only held-out test trials shown\n'
                 'Positive separation: between-group distances exceed within-group distances', fontsize=14)
    fig.savefig(output/'subgroup_test_examples.png', dpi=180, facecolor='white')
    plt.close(fig)
    examples.to_csv(output/'examples_selected_on_probe.csv', index=False)

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(output/'config.yaml')
    source = Path(cfg.source)
    metadata = pd.read_csv(source/'trials.csv')
    memberships = pd.read_csv(output/'memberships.csv')
    test = np.flatnonzero(metadata.partition.eq('test'))
    times = metadata.goCue_start_time.to_numpy()[test]
    gap = abs(times[:, None]-times[None])
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True)
    for row, group in enumerate(examples.itertuples()):
        with np.load(source/f'cache/trained_half_{group.target_half}.npz') as cache:
            embedding = cache['embedding'][test].astype(float)
            target_units = cache['unit_indices']
        membership = memberships.loc[memberships.group_id.eq(group.group_id)].set_index('unit_index').loc[target_units, 'member'].to_numpy(bool)
        order = np.r_[np.flatnonzero(membership), np.flatnonzero(~membership)]
        embedding /= np.linalg.norm(embedding, axis=-1, keepdims=True)
        distance = (1-embedding @ embedding.swapaxes(-1, -2)).mean(1)
        state = traces.loc[traces.group_id.eq(group.group_id) & traces.partition.eq('test'), 'state'].to_numpy()
        eligible = ((gap >= cfg.minimum_trial_gap_s) & (gap <= cfg.maximum_trial_gap_s)
                    & (state[None] != group.state))
        selected = (state == group.state) & (eligible.sum(1) > 0)
        weights = eligible[selected]/eligible[selected].sum(1, keepdims=True)
        same = distance[selected].mean(0)
        other = np.einsum('t,tij->ij', weights.mean(0), distance)
        matrices = [same, other, same-other]
        upper = max(same.max(), other.max())
        bound = max(abs(matrices[2]).max(), 1e-12)
        for col, (matrix, title) in enumerate(zip(matrices, ['Preferred state', 'Nearby other states', 'Preferred − other'])):
            ax = axes[row, col]
            options = dict(cmap='viridis', vmin=0, vmax=upper) if col < 2 else dict(cmap='RdBu_r', vmin=-bound, vmax=bound)
            plot = ax.imshow(matrix[np.ix_(order, order)], interpolation='nearest', **options)
            boundary = membership.sum()-.5
            ax.axhline(boundary, color='white', lw=.8)
            ax.axvline(boundary, color='white', lw=.8)
            ax.set(title=f'{title}\nHalf {group.target_half}, state {group.state} · {group.group_units}-neuron group',
                   xlabel='Fixed neuron order · candidate group first', ylabel='Neuron')
            fig.colorbar(plot, ax=ax, fraction=.046, pad=.03)
    fig.suptitle('Held-out neuron-distance matrices · group membership frozen before testing\n'
                 'Examples chosen on probe trials · white lines mark candidate subgroup · no test-time reclustering', fontsize=14)
    fig.savefig(output/'subgroup_distance_matrices.png', dpi=180, facecolor='white')
    plt.close(fig)
