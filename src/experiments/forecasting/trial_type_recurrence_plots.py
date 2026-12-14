"""Trial-type enrichment and complementary-neuron reconstruction figures."""
import numpy as np
import pandas as pd

from src.experiments.forecasting.trial_type_recurrence import LABELS, nearest, ratio_interval


def plot(cfg, table, units, counts, labels, classes, full_distance, shape_distance,
         neuron_summary, neuron_scores, predictions, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D

    colors = dict(state_and_trajectory='#2778a2', trajectory_only='#c26e32',
                  untrained_trajectory='#92999e', time_only='#8368a3')
    names = dict(state_and_trajectory='State + trajectory', trajectory_only='Trajectory only',
                 untrained_trajectory='Untrained trajectory', time_only='Time only')
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    targets = ['choice', 'reward', 'choice_reward']
    for ax, scope, title in zip(axes[0], ['minutes_50_60', 'full_session'], ['Minutes 50–60', 'Full December 10 session']):
        for i, name in enumerate(names):
            selected = labels.loc[(labels.scope == scope) & (labels.representation == name)].set_index('target').loc[targets]
            x = np.arange(3) + (i - 1.5) * .16
            ax.scatter(x, selected.enrichment, color=colors[name], label=names[name], s=35, zorder=3)
            if i < 2:
                ax.vlines(x, selected.ci_low, selected.ci_high, color=colors[name], lw=1.4)
        ax.axhline(1, color='#777777', ls='--', lw=.8)
        ax.set(xticks=np.arange(3), xticklabels=['Choice', 'Reward', 'Choice × reward'],
               ylabel='Neighbor agreement / eligible-pool chance', title=f'{title} · {int(selected.trials.iloc[0])} trials')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9, ncol=2, loc='upper left')
    time = table.goCue_start_time.to_numpy()
    gap = abs(time[:, None] - time[None, :])
    eligible = (gap >= cfg.minimum_trial_gap_s) & (gap <= cfg.maximum_trial_gap_s)
    target = table.choice_reward.to_numpy(int)
    matrices = []
    for distance in [full_distance, shape_distance]:
        neighbors = nearest(distance, eligible, cfg.neighbors)
        chance = eligible @ np.eye(4)[target] / eligible.sum(1, keepdims=True)
        observed = np.eye(4)[target[neighbors]].mean(1)
        matrices.append(np.array([observed[target == k].mean(0) / chance[target == k].mean(0) for k in range(4)]))
    maximum = max(2, np.max(matrices))
    for ax, matrix, title in zip(axes[1], matrices, ['State + trajectory', 'Trajectory only · trial mean removed']):
        im = ax.imshow(matrix, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=maximum))
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f'{value:.2f}×', ha='center', va='center', fontsize=11,
                    color='white' if value > maximum * .8 else '#222222')
        ax.set(xticks=range(4), yticks=range(4), xticklabels=['L reward', 'L omission', 'R reward', 'R omission'],
               yticklabels=['L reward', 'L omission', 'R reward', 'R omission'],
               xlabel='Neighbor trial type', ylabel='Query trial type', title=title)
        ax.tick_params(axis='x', rotation=25)
    fig.colorbar(im, ax=axes[1], shrink=.7, label='Neighbor frequency / eligible-pool frequency · 1 = chance')
    fig.suptitle('Do particular trial types recur in latent space?\n'
                 'Same four cue-aligned windows; 10 neighbors, 2–10 min away; full-session matrices below', fontsize=15)
    fig.savefig(output / 'trial_type_recurrence.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)
    order = ['latent_state', 'latent_trajectory', 'rate_and_speed', 'known_trial_type']
    selected = neuron_summary.loc[neuron_summary.split.eq('test')].set_index('model').loc[order]
    palette = ['#2778a2', '#c26e32', '#92999e', '#8368a3']
    for i, (_, row) in enumerate(selected.iterrows()):
        axes[0].vlines(i, row.ci_low * 100, row.ci_high * 100, color=palette[i], lw=2)
        axes[0].scatter(i, row.mse_gain * 100, color=palette[i], s=45)
        axes[0].annotate(f'{row.mse_gain:.1%}', (i, row.mse_gain * 100), xytext=(5, 6), textcoords='offset points', fontsize=9)
    axes[0].axhline(0, color='#777777', ls='--', lw=.8)
    axes[0].set(xticks=range(4), xticklabels=['Latent state', 'Latent trajectory', 'Rate + speed', 'Known trial type'],
                ylabel='MSE reduction vs local mean cue response (%)',
                title=f'{int(selected.trials.iloc[0])} held-out test trials · 318 target units')
    axes[0].tick_params(axis='x', rotation=20)
    scores = neuron_scores.loc[neuron_scores.model.eq('latent_trajectory')]
    comparison = scores.pivot(index='unit_index', columns='split', values='mse_gain').join(units[['ccf_acronym']])
    for region, color in [('CP', '#397fb1'), ('ACB', '#de9347')]:
        group = comparison[comparison.ccf_acronym.eq(region)]
        axes[1].scatter(group.probe * 100, group.test * 100, s=15, alpha=.65, label=region, color=color)
    axes[1].axhline(0, color='#888888', lw=.7)
    axes[1].axvline(0, color='#888888', lw=.7)
    axes[1].set(xlabel='Probe-trial MSE reduction (%)', ylabel='Test-trial MSE reduction (%)',
                title='Neuron-specific recurrence · one point per unit\nPositive values improve on the shared cue-response baseline')
    axes[1].set_xscale('symlog', linthresh=10)
    axes[1].set_yscale('symlog', linthresh=10)
    axes[1].set_xticks([-500, -100, -20, 0, 20], labels=['−500', '−100', '−20', '0', '20'])
    axes[1].set_yticks([-500, -100, -20, 0, 20], labels=['−500', '−100', '−20', '0', '20'])
    axes[1].text(.03, .03, 'Axes linear within ±10%; logarithmic outside',
                 transform=axes[1].transAxes, fontsize=8)
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Do recurring states predict neurons excluded from the state input?\n'
                 'Opposite neuron half selects training-trial neighbors; target = trial-centered √(250-ms spike counts)', fontsize=14)
    fig.savefig(output / 'heldout_neuron_recurrence.png', dpi=180, facecolor='white')
    plt.close(fig)

    # Select on probe data only; display test data, including failures to generalize.
    ranking = neuron_scores.loc[neuron_scores.model.eq('latent_trajectory') & neuron_scores.split.eq('probe')
                               & neuron_scores.decoder_label.eq('sua')].sort_values('mse_gain', ascending=False)
    examples = pd.concat([ranking[ranking.ccf_acronym.eq(region)].head(2) for region in ['CP', 'ACB']])
    examples.to_csv(output / 'example_units_selected_on_probe.csv', index=False)
    test = predictions['test']
    query = test['query']
    uncertainty = []
    groups = table.analysis_block.to_numpy()[query]
    for row in examples.itertuples():
        i = int(row.unit_index)
        baseline, error = test['baseline_errors'][:, i], test['latent_trajectory'][:, i]
        control = test['rate_and_speed'][:, i]
        ci = ratio_interval(error, baseline, groups, cfg, gain=True)
        difference = ratio_interval(control - error, baseline, groups, cfg)
        uncertainty.append(dict(unit_id=row.unit_id, region=row.ccf_acronym,
                                test_gain=1-error.sum()/baseline.sum(), ci_low=ci[0], ci_high=ci[1],
                                rate_speed_gain=1-control.sum()/baseline.sum(),
                                gain_over_rate_speed=(control-error).sum()/baseline.sum(),
                                difference_ci_low=difference[0], difference_ci_high=difference[1]))
    pd.DataFrame(uncertainty).to_csv(output / 'example_unit_test_uncertainty.csv', index=False)
    actual = counts[query] / .25
    predicted = test['predicted_rates']
    centers = np.linspace(-1, 3, 17)[:-1] + .125
    type_colors = ['#236db5', '#86b7d6', '#d77325', '#edb881']
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, row in zip(axes.flat, examples.itertuples()):
        i = int(row.unit_index)
        for label, color in enumerate(type_colors):
            subset = table.choice_reward.to_numpy()[query] == label
            ax.plot(centers, actual[subset, i].mean(0), color=color, lw=1.7)
            ax.plot(centers, predicted[subset, i].mean(0), color=color, lw=1.4, ls='--')
        test_gain = neuron_scores.loc[(neuron_scores.unit_index == i) & neuron_scores.split.eq('test')
                                     & neuron_scores.model.eq('latent_trajectory'), 'mse_gain'].iloc[0]
        ax.axvline(0, color='#999999', lw=.7)
        ax.set(xlabel='Time from cue (s)', ylabel='Firing rate (Hz)',
               title=f'{row.ccf_acronym} unit {row.unit_id} · {row.label}\n'
                     f'Probe improvement {row.mse_gain:.1%}; test {test_gain:.1%}')
        ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], color=c, label=n) for c, n in zip(type_colors, LABELS)]
    handles += [Line2D([], [], color='#444444', label='Observed test activity'),
                Line2D([], [], color='#444444', ls='--', label='Predicted from other-neuron states')]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Neuron examples selected on probe trials, evaluated on separate test trials\n'
                 'Actual firing rates shown; reconstruction scores use trial-centered square-root counts', fontsize=14)
    fig.savefig(output / 'recurring_neuron_examples.png', dpi=180, facecolor='white')
    plt.close(fig)
