"""Held-out strategy comparisons and explicitly descriptive behavior-state figures."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data.io import resolve
from src.experiments.responses.foraging_strategy_models import histories, losses

LABELS = dict(persistence='Choice persistence', hmm_1='Reward-history GLM',
              session_glm='GLM + session bias', drift='Smooth drift', loss_counting='Loss counting',
              q_learning='Q learning + persistence', hmm_2='2-state GLM-HMM', hmm_3='3-state GLM-HMM',
              selected_hmm='Selected GLM-HMM (1 SE)', selected_nonstate='Selected nonstate model',
              minimum_loss_hmm='Selected GLM-HMM (minimum loss)')
COLORS = ['#4c78a8', '#e0a044', '#7c669b']


def paired_intervals(predictions, cfg, reference='selected_nonstate'):
    rng = np.random.default_rng(cfg.seed)
    pivot = predictions.pivot(index=['animal', 'recording_file', 'block', 'source_trial_row'],
                              columns='model', values='joint_loss')
    results = []
    for model in LABELS:
        if model == reference:
            continue
        gain = pivot[reference] - pivot[model]
        for animal, values in gain.groupby(level='animal'):
            draws, estimates = [], []
            for _, recording in values.groupby(level='recording_file'):
                blocks = recording.groupby(level='block').agg(['sum', 'count'])
                index = rng.integers(len(blocks), size=(cfg.bootstrap_repeats, len(blocks)))
                draws.append(blocks['sum'].to_numpy()[index].sum(axis=1)
                             / blocks['count'].to_numpy()[index].sum(axis=1))
                estimates.append(recording.mean())
            distribution = np.mean(draws, axis=0)
            results.append(dict(animal=animal, model=model, gain=np.mean(estimates),
                                low=np.quantile(distribution, .025), high=np.quantile(distribution, .975)))
    return pd.DataFrame(results)


def summaries(predictions, cfg):
    output = resolve(cfg.output)
    records = predictions.groupby(['animal', 'recording_file', 'model'])[
        ['joint_loss', 'response_loss', 'side_loss', 'correct']].mean().reset_index()
    animals = records.groupby(['animal', 'model'])[
        ['joint_loss', 'response_loss', 'side_loss', 'correct']].mean().reset_index()
    intervals = paired_intervals(predictions, cfg)
    animals = animals.merge(intervals, on=['animal', 'model'], how='left')
    population = animals.groupby('model')[['joint_loss', 'response_loss', 'side_loss', 'correct']].mean()
    rng = np.random.default_rng(cfg.seed)
    for name, frame in intervals.groupby('model'):
        values = frame.gain.to_numpy()
        draws = rng.choice(values, (cfg.bootstrap_repeats, len(values)), replace=True).mean(axis=1)
        signs = np.array(list(product([-1, 1], repeat=len(values))))
        population.loc[name, 'gain'] = values.mean()
        population.loc[name, 'animal_bootstrap_low'] = np.quantile(draws, .025)
        population.loc[name, 'animal_bootstrap_high'] = np.quantile(draws, .975)
        population.loc[name, 'animal_sign_p'] = np.mean(
            np.abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12)
    records.to_csv(output / 'recording_scores.csv', index=False)
    animals.to_csv(output / 'animal_scores.csv', index=False)
    population.to_csv(output / 'population_scores.csv')
    comparisons = []
    for reference in ['hmm_1', 'session_glm', 'drift', 'selected_nonstate']:
        frame = paired_intervals(predictions, cfg, reference)
        frame = frame[frame.model.isin(['hmm_2', 'hmm_3', 'selected_hmm', 'minimum_loss_hmm',
                                       'q_learning', 'loss_counting'])]
        comparisons.append(frame.assign(reference=reference))
    comparisons = pd.concat(comparisons, ignore_index=True)
    comparisons.to_csv(output / 'paired_comparisons.csv', index=False)
    population_pairs = []
    for (model, reference), group in comparisons.groupby(['model', 'reference']):
        values = group.gain.to_numpy()
        # With four animals the full empirical bootstrap has only 4**4 draws.
        draw = np.array(list(product(range(len(values)), repeat=len(values))))
        bootstrap = values[draw].mean(axis=1)
        signs = np.array(list(product([-1, 1], repeat=len(values))))
        population_pairs.append(dict(model=model, reference=reference, animals=len(values),
            gain=values.mean(), low=np.quantile(bootstrap, .025), high=np.quantile(bootstrap, .975),
            animal_sign_p=np.mean(abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12)))
    pd.DataFrame(population_pairs).to_csv(output / 'population_comparisons.csv', index=False)
    return records, animals, population


def model_plot(animals, population, selection, cfg):
    names = [name for name in LABELS if name not in ['hmm_1', 'minimum_loss_hmm']]
    fig, axes = plt.subplots(1, 5, figsize=(13.4, 4.6), sharey=True,
                             gridspec_kw={'width_ratios': [1.25, 1, 1, 1, 1]})
    y = np.arange(len(names))
    for ax, animal in zip(axes[1:], sorted(animals.animal.unique())):
        frame = animals[animals.animal == animal].set_index('model').loc[names]
        for i, row in enumerate(frame.itertuples()):
            color = '#4c78a8' if row.Index.startswith(('hmm_', 'selected_hmm')) else '#747474'
            ax.plot([row.low, row.high], [i, i], color=color, lw=1.3)
            ax.scatter(row.gain, i, color=color, s=30)
        chosen = selection[selection.animal == animal].selected_states.value_counts().sort_index()
        detail = ', '.join(f'K={k}: {count}/5' for k, count in chosen.items())
        ax.set_title(f'{animal}\n{detail}', fontsize=10)
    frame = population.loc[names]
    for i, row in enumerate(frame.itertuples()):
        color = '#4c78a8' if row.Index.startswith(('hmm_', 'selected_hmm')) else '#747474'
        axes[0].scatter(row.gain, i, color=color, s=40)
    axes[0].set_title('Equal-animal mean', fontsize=11)
    for ax in axes:
        ax.axvline(0, color='#999999', lw=.8)
        ax.grid(axis='x', alpha=.12)
        ax.spines[['right', 'top', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Gain vs 1-state GLM\n(nats / trial)', fontsize=10)
    axes[0].set_yticks(y, [LABELS[name] for name in names], fontsize=10)
    axes[0].invert_yaxis()
    limits = (min(ax.get_xlim()[0] for ax in axes[1:]), max(ax.get_xlim()[1] for ax in axes[1:]))
    for ax in axes[1:]:
        ax.set_xlim(limits)
    fig.tight_layout(w_pad=1.1)
    fig.savefig(resolve(cfg.output) / 'strategy_prediction.png', dpi=180)
    plt.close(fig)


def outcome_history_plot(predictions, cfg):
    table = predictions[predictions.model == 'hmm_1'].copy()
    observations = []
    for _, recording in table.groupby('recording_file'):
        previous, previous_row, streak, last_reward = None, None, 0, None
        for row in recording.sort_values('source_trial_row').itertuples():
            if previous_row is not None and row.source_trial_row != previous_row + 1:
                previous, streak, last_reward = None, 0, None
            previous_row = row.source_trial_row
            if row.choice == 2:
                continue
            if previous is not None:
                category = 0 if last_reward else min(streak, 3)
                probability = (row.p_right if previous == 1 else row.p_left) / (row.p_left + row.p_right)
                observations.append(dict(animal=row.animal, recording_file=row.recording_file,
                    block=row.block, category=category, stay=int(row.choice == previous), prediction=probability))
            streak = 0 if row.reward else (streak + 1 if row.choice == previous else 1)
            previous, last_reward = row.choice, row.reward
    observations = pd.DataFrame(observations)
    summary = observations.groupby(['animal', 'category']).agg(
        observed=('stay', 'mean'), predicted=('prediction', 'mean'), trials=('stay', 'size')).reset_index()
    # Resample contiguous blocks within recording; these are descriptive
    # conditional-behavior intervals, not across-animal population inference.
    rng = np.random.default_rng(cfg.seed)
    for (animal, category), frame in observations.groupby(['animal', 'category']):
        blocks = frame.groupby(['recording_file', 'block']).stay.agg(['sum', 'count'])
        sampled = rng.integers(len(blocks), size=(cfg.bootstrap_repeats, len(blocks)))
        values = blocks['sum'].to_numpy()[sampled].sum(axis=1) / blocks['count'].to_numpy()[sampled].sum(axis=1)
        index = summary.animal.eq(animal) & summary.category.eq(category)
        summary.loc[index, 'low'], summary.loc[index, 'high'] = np.quantile(values, [.025, .975])
    summary.to_csv(resolve(cfg.output) / 'outcome_history_behavior.csv', index=False)
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.0), sharey=True)
    for ax, animal in zip(axes, sorted(summary.animal.unique())):
        frame = summary[summary.animal == animal].sort_values('category')
        ax.errorbar(frame.category, frame.observed, yerr=[frame.observed-frame.low, frame.high-frame.observed],
                    fmt='o', color='#333333', capsize=2, label='Observed')
        ax.plot(frame.category, frame.predicted, 'o-', color=COLORS[0], lw=1.4,
                markersize=4, label='Held-out GLM')
        ax.set(title=str(animal), xticks=range(4), xticklabels=['Reward', '1', '2', '3+'],
               ylim=(.55, 1.03), yticks=[.6, .7, .8, .9, 1], xlabel='Previous outcome / omission streak')
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    axes[0].set_ylabel('Probability of staying on same side')
    axes[-1].legend(frameon=False, fontsize=9, loc='lower left')
    fig.tight_layout()
    fig.savefig(resolve(cfg.output) / 'outcome_history_behavior.png', dpi=180)
    plt.close(fig)


def descriptive_figures(states, parameters, selection, predictions, cfg):
    animals = sorted(states.animal.unique())
    fig, axes = plt.subplots(8, 1, figsize=(13, 8.8), sharex=False,
                             gridspec_kw={'height_ratios': [1, .75] * 4})
    occupancy, profiles = [], []
    for index, animal in enumerate(animals):
        group = states[states.animal == animal].reset_index(drop=True)
        selected = selection[selection.animal == animal].selected_states
        count = int(selected.mode().min())
        # The longest recording per animal is selected independently of model fit.
        longest = group.groupby('recording_file').size().idxmax()
        recording = group[group.recording_file == longest]
        ax, state_ax = axes[2 * index:2 * index + 2]
        for reward, marker in [(0, '|'), (1, 'o')]:
            rows = recording[recording.reward == reward]
            ax.scatter(rows.source_trial_row + 1, rows.choice, s=13 if reward else 24,
                       marker=marker, color='#333333', linewidth=.8)
        ax.set(yticks=[0, 1, 2], yticklabels=['L', 'R', 'No response'], ylim=(-.4, 2.4))
        date = longest.split('_')[1]
        ax.set_title(f'{animal}  ·  {date}  ·  {count} state(s) selected', loc='left', fontsize=11)
        for state in range(count):
            if count > 1:
                state_ax.plot(recording.source_trial_row + 1, recording[f'k{count}_before_{state}'],
                              color=COLORS[state], lw=1.1, label=f'State {state + 1}')
            for name, session in group.groupby('recording_file'):
                occupancy.append(dict(animal=animal, recording_file=name, states=count, state=state,
                                      occupancy=session[f'k{count}_filtered_{state}'].mean()))
        if count == 1:
            forecast = predictions[(predictions.recording_file == longest) & (predictions.model == 'hmm_1')]
            forecast = forecast.sort_values('source_trial_row')
            state_ax.plot(forecast.source_trial_row + 1, forecast.p_right / (forecast.p_left + forecast.p_right),
                          lw=.9, color=COLORS[0], label='Right | response')
            state_ax.plot(forecast.source_trial_row + 1, forecast.p_no_response,
                          lw=.9, color='#777777', label='No response')
        state_ax.set(ylabel='Probability' if count == 1 else 'P(state)', ylim=(-.03, 1.03), yticks=[0, .5, 1])
        state_ax.legend(frameon=False, fontsize=8, ncol=max(count, 2), loc='upper right')
        state_ax.set_xlabel('Trial', fontsize=9)
        for panel in [ax, state_ax]:
            panel.set_xlim(0, recording.source_trial_row.max() + 2)
            panel.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelbottom=False)
        history = histories(group, None, cfg.history_lags)
        side_history = np.c_[history[:, :2 * cfg.history_lags], np.ones(len(group))]
        engage_history = np.c_[history[:, 2 * cfg.history_lags:4 * cfg.history_lags], np.ones(len(group))]
        previous = side_history[:, 0] + side_history[:, cfg.history_lags]
        valid = previous != 0
        for state in range(count):
            weights = parameters[(parameters.animal == animal) & (parameters.states == count)
                                  & (parameters.state == state)]
            side = weights[weights.family == 'side_weights'].sort_values('index').value.to_numpy()
            engage = weights[weights.family == 'engage_weights'].sort_values('index').value.to_numpy()
            row = dict(animal=animal, states=count, state=state,
                       respond_probability=expit(engage_history @ engage).mean())
            for reward in [0, 1]:
                design = side_history[valid].copy()
                design[:, 0] = previous[valid] * reward
                design[:, cfg.history_lags] = previous[valid] * (1 - reward)
                right = expit(design @ side)
                row[f'stay_after_{"reward" if reward else "omission"}'] = np.where(previous[valid] > 0, right, 1 - right).mean()
            profiles.append(row)
    fig.tight_layout(h_pad=.65)
    fig.savefig(resolve(cfg.output) / 'strategy_timelines.png', dpi=180)
    plt.close(fig)
    occupancy, profiles = pd.DataFrame(occupancy), pd.DataFrame(profiles)
    occupancy.to_csv(resolve(cfg.output) / 'descriptive_occupancy.csv', index=False)
    profiles.to_csv(resolve(cfg.output) / 'descriptive_profiles.csv', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(12.7, 5.2), gridspec_kw={'height_ratios': [.65, 1.4]})
    metrics = ['stay_after_reward', 'stay_after_omission', 'respond_probability']
    for index, animal in enumerate(animals):
        values = occupancy[occupancy.animal == animal].groupby('state').occupancy.mean()
        left = 0
        for state, value in values.items():
            axes[0, index].barh(0, value, left=left, color=COLORS[state], height=.45)
            axes[0, index].text(left + value / 2, 0, f'{100 * value:.0f}%', ha='center', va='center', fontsize=10)
            left += value
        axes[0, index].set(xlim=(0, 1), ylim=(-.5, .5), xticks=[], yticks=[], title=str(animal))
        axes[0, index].spines[:].set_visible(False)
        for row in profiles[profiles.animal == animal].itertuples():
            axes[1, index].plot(range(3), [getattr(row, key) for key in metrics], 'o-',
                                color=COLORS[row.state], label=f'State {row.state + 1}')
        axes[1, index].set(xticks=range(3), xticklabels=['Stay after\nreward', 'Stay after\nomission', 'Respond'],
                           ylim=(0, 1.03), yticks=[0, .5, 1])
        axes[1, index].spines[['right', 'top']].set_visible(False)
        axes[1, index].grid(axis='y', alpha=.15)
        axes[1, index].legend(frameon=False, fontsize=8)
    axes[0, 0].set_ylabel('Occupancy')
    axes[1, 0].set_ylabel('Model probability')
    fig.tight_layout()
    fig.savefig(resolve(cfg.output) / 'strategy_profiles.png', dpi=180)
    plt.close(fig)


def report(cfg):
    output = resolve(cfg.output)
    audit = pd.read_csv(output / 'cohort_audit.csv')
    def collect(suffix):
        return pd.concat([pd.read_csv(output / f'{animal}_{suffix}.csv')
                          for animal in sorted(audit.animal.unique())], ignore_index=True)
    predictions, selection = collect('predictions'), collect('selection')
    # Check whether the one-standard-error preference for fewer states drives
    # the result. This alternative also selects strictly inside outer training.
    alternative = []
    for row in selection.itertuples():
        name = min(['hmm_1', 'hmm_2', 'hmm_3'], key=lambda name: getattr(row, name))
        frame = predictions[(predictions.animal == row.animal) & (predictions.fold == row.fold)
                             & (predictions.model == name)].copy()
        frame['model'] = 'minimum_loss_hmm'
        alternative.append(frame)
        selection.loc[(selection.animal == row.animal) & (selection.fold == row.fold), 'minimum_loss_states'] = int(name[-1])
    # A training-only class-frequency baseline puts absolute prediction quality
    # on an interpretable scale; it has no behavioral history inputs.
    trials = predictions[predictions.model == 'hmm_1']
    constant = []
    for (_, fold), frame in trials.groupby(['recording_file', 'fold']):
        train = trials[(trials.recording_file == frame.recording_file.iloc[0]) & (trials.fold != fold)]
        counts = np.bincount(train.choice, minlength=3) + 1
        p = np.tile(counts / counts.sum(), (len(frame), 1))
        frame = frame.copy()
        frame[['p_left', 'p_right', 'p_no_response']] = p
        frame['joint_loss'], frame['response_loss'], frame['side_loss'] = losses(p, frame.choice.to_numpy())
        frame['correct'], frame['model'] = p.argmax(axis=1) == frame.choice.to_numpy(), 'session_frequency'
        constant.append(frame)
    predictions = pd.concat([predictions, *alternative, *constant], ignore_index=True)
    records, animals, population = summaries(predictions, cfg)
    selection.to_csv(output / 'model_selection.csv', index=False)
    comparisons = paired_intervals(predictions, cfg, reference='hmm_1')
    model_plot(comparisons, comparisons.groupby('model').gain.mean().to_frame(), selection, cfg)
    descriptive_figures(collect('descriptive_states'), collect('parameters'), selection, predictions, cfg)
    outcome_history_plot(predictions, cfg)
    print(population.to_string(), flush=True)
    print('\nState selection:\n' + selection.groupby(['animal', 'selected_states']).size().to_string(), flush=True)

