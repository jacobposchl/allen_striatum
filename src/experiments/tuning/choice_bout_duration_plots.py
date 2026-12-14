"""Session variance, unit-level evidence, and duration-stratified examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {'reward': '#23865d', 'omission': '#bd7031'}


def plot_results(output, cfg):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    summary = pd.read_csv(output/'session_duration_variance.csv')
    trials = pd.read_csv(output/'trial_bouts.csv')
    metrics = pd.read_csv(output/'neuron_shape_associations.csv')
    sessions = sorted(summary.session.unique())
    positions = np.arange(len(sessions))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True, sharex=True, layout='constrained')
    maximum = summary.variance_upper_s2.max()
    for ax, outcome in zip(axes, COLORS):
        part = summary.loc[summary.outcome.eq(outcome)].set_index('session').reindex(sessions)
        ax.hlines(positions, part.variance_lower_s2, part.variance_upper_s2, color=COLORS[outcome], lw=2)
        ax.scatter(part.variance_s2, positions, color=COLORS[outcome], s=35, zorder=3)
        for y, row in enumerate(part.itertuples()):
            ax.text(maximum*1.04, y, f'n={int(row.trials)}', va='center', fontsize=9)
        ax.set(title='Reward trials' if outcome == 'reward' else 'Omission trials',
               xlabel='Within-session bout-duration variance (s²)', yticks=positions,
               yticklabels=sessions, xlim=(0, maximum*1.25))
        ax.grid(axis='x', color='#e5e7eb')
    axes[0].invert_yaxis()
    fig.savefig(output/'bout_duration_variance.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True, sharex=True, layout='constrained')
    for ax, outcome in zip(axes, COLORS):
        samples = [trials.loc[trials.status.eq('included') & trials.session.eq(s) &
                             trials.outcome.eq(outcome), 'duration_s'].to_numpy() for s in sessions]
        ax.boxplot(samples, positions=positions, vert=False, widths=.55, patch_artist=True,
                   boxprops=dict(facecolor=COLORS[outcome], alpha=.5),
                   medianprops=dict(color='black'), flierprops=dict(marker='.', markersize=3, alpha=.4))
        ax.set(title='Reward trials' if outcome == 'reward' else 'Omission trials',
               xlabel='Choice-bout duration (s)', yticks=positions, yticklabels=sessions)
        ax.grid(axis='x', color='#e5e7eb')
    axes[0].invert_yaxis()
    fig.savefig(output/'bout_duration_distributions.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True, sharex=True, layout='constrained')
    rng = np.random.default_rng(7)
    for ax, outcome in zip(axes, COLORS):
        for y, session in enumerate(sessions):
            part = metrics.loc[metrics.session.eq(session) & metrics.outcome.eq(outcome) & metrics.p_value.notna()]
            positions_jitter = y+rng.uniform(-.2, .2, len(part))
            for sig, color, label in [(False, '#b9c0c9', 'Not significant'), (True, COLORS[outcome], 'FDR < 0.05')]:
                mask = part.significant.eq(sig).to_numpy()
                ax.scatter(100*part.cv_incremental_r2.to_numpy()[mask], positions_jitter[mask],
                           color=color, s=20, alpha=.8, label=label if y == 0 else None)
        ax.axvline(0, color='#555555', lw=.8)
        subset = metrics.loc[metrics.outcome.eq(outcome)]
        ax.set(title=f'{outcome.title()} · {int(subset.significant.sum())}/{subset.p_value.notna().sum()} significant',
               xlabel='Held-out shape error reduction from duration (%)',
               yticks=positions, yticklabels=sessions)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis='x', color='#e5e7eb')
    axes[0].invert_yaxis()
    fig.savefig(output/'neuron_shape_associations.png', dpi=200)
    plt.close(fig)
    plot_examples(output, metrics, trials, cfg)


def plot_examples(output, metrics, trials, cfg):
    inventory = pd.read_csv(output/'recordings.csv').set_index('session')
    examples = []
    for outcome in COLORS:
        candidates = metrics.loc[metrics.outcome.eq(outcome) & metrics.p_value.notna()].copy()
        candidates['positive_cv'] = candidates.cv_incremental_r2 > 0
        candidates = candidates.sort_values(['significant', 'positive_cv', 'cv_incremental_r2', 'p_value'],
                                            ascending=[False, False, False, True])
        # Prefer different sessions so one recording cannot dominate the examples.
        first = candidates.drop_duplicates('session').head(2)
        examples.extend(first.to_dict('records'))
    if not examples:
        return
    pd.DataFrame(examples).to_csv(output/'example_neurons.csv', index=False)
    curves = []
    fig, axes = plt.subplots(2, len(examples), figsize=(4.1*len(examples), 7), squeeze=False, layout='constrained')
    for column, example in enumerate(examples):
        session, outcome, unit_id = example['session'], example['outcome'], example['unit_id']
        with np.load(output/'cache'/inventory.loc[session, 'cache']) as cache:
            unit_index = np.flatnonzero(cache['unit_id'] == unit_id)[0]
            part = trials.loc[trials.session.eq(session)].set_index('stored_trial_index').loc[cache['stored_trial_index']]
            mask = part.outcome.eq(outcome).to_numpy()
            counts = cache['counts'][mask, unit_index].astype(float)
            edges = cache['edges_s']
        part = part.loc[mask]
        active = counts.sum(1) > 0
        counts, part = counts[active], part.loc[active]
        duration = part.duration_s.to_numpy()
        cuts = np.quantile(duration, [1/3, 2/3])
        groups = np.searchsorted(cuts, duration, side='left')
        times = (edges[:-1]+edges[1:])/2
        shape = counts/counts.sum(1, keepdims=True)
        for g, color, name in zip(range(3), ['#386cb0', '#a9a9a9', '#c33c54'], ['Short', 'Middle', 'Long']):
            selected = groups == g
            if not selected.any():
                continue
            median = np.median(duration[selected])
            for row, values in enumerate([counts/float(cfg.bin_size_s), 100*shape]):
                mean = values[selected].mean(0)
                axes[row, column].plot(times, mean, color=color, lw=1.8,
                                       label=f'{name}: {median:.2f} s (n={selected.sum()})')
                for t, value in zip(times, mean):
                    curves.append(dict(session=session, outcome=outcome, unit_id=unit_id,
                                       representation='rate_hz' if row == 0 else 'spike_fraction_percent',
                                       duration_group=name, median_duration_s=median, trials=int(selected.sum()),
                                       time_s=t, mean=value))
            axes[0, column].axvline(median, color=color, ls=':', alpha=.7)
        title = (f"{session}\n{outcome.title()} · unit {unit_id} · {example['region']}\n"
                 f"q={example['q_value']:.3g}; held-out gain={100*example['cv_incremental_r2']:.2f}%")
        axes[0, column].set_title(title, fontsize=10)
        axes[0, column].legend(frameon=False, fontsize=8)
        for row in range(2):
            axes[row, column].axvline(0, color='black', ls='--', lw=.8)
            axes[row, column].set(xlim=(edges[0], edges[-1]), xlabel='Time from bout onset (s)',
                                  ylabel='Firing rate (Hz)' if row == 0 else 'Spikes per bin (% of trial total)')
    fig.savefig(output/'duration_shape_examples.png', dpi=200)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(output/'example_response_curves.csv', index=False)
