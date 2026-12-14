"""Figures for behavioral validation and the linked neural tests."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(output, cfg):
    pre_label = 'Pre-cue' if cfg.get('pre_anchor') == 'go_cue' else 'Pre-choice'
    post_label = 'Post-choice' if cfg.get('post_anchor') == 'choice' else 'Post-outcome'
    fits = pd.read_csv(output/'behavior_validation.csv')
    tests = pd.read_csv(output/'neuron_tests.csv')
    summary = pd.read_csv(output/'session_summary.csv')
    next_sessions = pd.read_csv(output/'next_choice_sessions.csv').set_index('session')
    sessions = fits.session.to_list()
    positions = np.arange(len(sessions))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')
    for column, label, color in [('previous_choice', 'Previous choice', '#9ca3af'),
                                  ('five_trial_history', 'Five-trial history', '#3574a5'),
                                  ('q_sticky', 'Q learning + persistence', '#bb6538')]:
        ax.scatter(fits[column+'_log_loss'], positions, color=color, label=label, s=35)
    ax.set(yticks=positions, yticklabels=sessions, xlabel='Held-out choice log loss (lower is better)',
           title='Behavioral validation · first 40% fitted, final 60% evaluated')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(output/'behavior_validation.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17, 7), sharey=True, layout='constrained')
    percentages = 100*summary.significant/summary.tested.replace(0, np.nan)
    maximum = max(10, 10*np.ceil(percentages.max()/10))
    for ax, name, label, color in zip(axes, ['pre_action', 'pre_value', 'post_outcome', 'post_expectation'],
                                     [f'{pre_label} action', f'{pre_label} chosen value',
                                      f'{post_label} reward', f'{post_label} expectation'],
                                     ['#6d6ba7', '#3574a5', '#288866', '#bb6538']):
        part = summary.loc[summary.test.eq(name)].set_index('session').reindex(sessions)
        denominator = part.tested.replace(0, np.nan)
        ax.barh(positions, 100*part.significant/denominator, color='#d6d9df', height=.65, label='FDR < 0.05')
        ax.barh(positions, 100*part.supported/denominator, color=color, height=.65, label='Also held-out gain > 0')
        ax.set(title=label, xlabel='Tested units (%)', yticks=positions, yticklabels=sessions, xlim=(0, maximum))
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[-1].legend(loc='lower right', fontsize=8, frameon=False)
    fig.savefig(output/'neural_association_summary.png', dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7), layout='constrained')
    rng = np.random.default_rng(3)
    for y, session in enumerate(sessions):
        part = tests.loc[tests.session.eq(session) & tests.test.eq('next_choice')]
        jitter = y+rng.uniform(-.2, .2, len(part))
        ax.scatter(part.cv_gain, jitter, s=17, color=np.where(part.supported, '#288866', '#aeb7c2'), alpha=.8)
        if part.empty:
            row = next_sessions.loc[session]
            ax.text(.98, y, f'Not tested: {int(row.switches)} switches', transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=9, color='#555555')
    ax.axvline(0, color='black', lw=.8)
    ax.set(yticks=positions, yticklabels=sessions,
           xlabel=f'Held-out log-loss improvement from {post_label.lower()} spikes (nats/trial)',
           title=f'Next choice · beyond history, behavior, values, and {pre_label.lower()} spikes')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    fig.savefig(output/'next_choice_neural_gain.png', dpi=200)
    plt.close(fig)
    plot_examples(output, tests, cfg)


def plot_examples(output, tests, cfg):
    examples = []
    for name in ['pre_value', 'post_expectation']:
        part = tests.loc[tests.test.eq(name) & tests.supported].sort_values('cv_gain', ascending=False)
        examples.extend(part.drop_duplicates('session').head(2).to_dict('records'))
    if not examples:
        return
    pd.DataFrame(examples).to_csv(output/'example_neurons.csv', index=False)
    fig, axes = plt.subplots(1, len(examples), figsize=(4.7*len(examples), 4.5), squeeze=False, layout='constrained')
    curve_rows = []
    for ax, example in zip(axes.flat, examples):
        folder = output/'cache'/example['recording']
        trials = pd.read_csv(folder/'trials.csv')
        trials = trials.loc[trials.neural_eligible].reset_index(drop=True)
        with np.load(folder/'responses.npz') as arrays:
            index = np.flatnonzero(arrays['unit_id'] == example['unit_id'])[0]
            pre = example['test'] == 'pre_value'
            counts = arrays['pre_counts' if pre else 'post_counts'][:, index].astype(float)
            times = arrays['pre_centers' if pre else 'post_centers']
        strata = trials.animal_response if pre else trials.rewarded
        for group, style in [(0, '-'), (1, '--')]:
            mask = strata.eq(group)
            median = trials.loc[mask, 'q_chosen'].median()
            for high, color in [(False, '#3976ad'), (True, '#bd485b')]:
                keep = mask & (trials.q_chosen.gt(median) if high else trials.q_chosen.le(median))
                if not keep.any():
                    continue
                mean = counts[keep].mean(0)/float(cfg.bin_size_s)
                name = (['Left', 'Right'] if pre else ['Omission', 'Reward'])[group]
                label = f'{name} · {"high" if high else "low"} Q (n={keep.sum()})'
                ax.plot(times, mean, color=color, ls=style, label=label)
                curve_rows.extend(dict(session=example['session'], unit_id=example['unit_id'], test=example['test'],
                                       group=name, high_q=high, trials=int(keep.sum()), time_s=t, rate_hz=v)
                                  for t, v in zip(times, mean))
        ax.set(title=f"{example['session']}\nUnit {example['unit_id']} · {example['region']}\n"
                     f"q={example['q_value']:.3g}; held-out gain={100*example['cv_gain']:.2f}%",
               xlabel=('Time from go cue (s)' if cfg.get('pre_anchor') == 'go_cue' else 'Time from choice (s)')
                      if pre else ('Time from choice lick (s)' if cfg.get('post_anchor') == 'choice' else 'Time from outcome (s)'),
               ylabel='Firing rate (Hz)')
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(output/'value_outcome_examples.png', dpi=200)
    plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(output/'example_response_curves.csv', index=False)
