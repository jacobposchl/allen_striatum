"""Per-recording readouts and equal-session summaries of the shared encoder."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.forecasting.evaluate import evaluate_run


def evaluate_cohort(cfg, records, model, output):
    output = Path(output)
    history = pd.read_csv(output / 'training.csv')
    choice, forecast, counts = [], [], []
    for key, data in records.items():
        print(f'Evaluating {key}', flush=True)
        directory = output / 'recordings' / key
        scores, windows, trials = evaluate_run(cfg, data, model, directory, history=history)
        metadata = dict(recording_id=key, session=data.info['session'], animal=data.info['animal'])
        choice.append(scores.assign(**metadata))
        forecast.append(windows.assign(**metadata))
        for partition, group in trials.groupby('partition'):
            labels = group.drop_duplicates('trial_index').choice
            counts.append(dict(**metadata, partition=partition, trials=len(labels),
                               left=int(labels.eq(0).sum()), right=int(labels.eq(1).sum())))
    choice = pd.concat(choice, ignore_index=True)
    forecast = pd.concat(forecast, ignore_index=True)
    choice.to_csv(output / 'choice_scores_by_recording.csv', index=False)
    forecast.to_csv(output / 'forecast_windows.csv', index=False)
    pd.DataFrame(counts).to_csv(output / 'evaluation_trials.csv', index=False)
    # First average recordings within each session, then weight sessions equally.
    per_session = choice.groupby(['animal', 'session', 'representation', 'offset_s']).agg(
        balanced_accuracy=('balanced_accuracy', 'mean'), roc_auc=('roc_auc', 'mean')).reset_index()
    per_session.to_csv(output / 'choice_scores_by_session.csv', index=False)
    summary = per_session.groupby(['representation', 'offset_s']).agg(
        balanced_accuracy=('balanced_accuracy', 'mean'), session_min=('balanced_accuracy', 'min'),
        session_max=('balanced_accuracy', 'max'), sessions=('balanced_accuracy', 'size'),
        roc_auc=('roc_auc', 'mean')).reset_index()
    summary.to_csv(output / 'choice_summary.csv', index=False)
    per_recording = forecast.groupby(['animal', 'session', 'recording_id', 'partition', 'representation']).nll.mean().reset_index()
    per_recording.to_csv(output / 'forecast_scores_by_recording.csv', index=False)
    forecast_sessions = per_recording.groupby(['animal', 'session', 'partition', 'representation']).nll.mean().reset_index()
    forecast_summary = forecast_sessions.groupby(['partition', 'representation']).agg(
        nll=('nll', 'mean'), session_min=('nll', 'min'), session_max=('nll', 'max'),
        sessions=('nll', 'size')).reset_index()
    forecast_summary.to_csv(output / 'forecast_summary.csv', index=False)
    plot_cohort(output, history, per_session, summary, forecast_sessions)
    print(summary.loc[summary.representation.eq('dynamic')].to_string(index=False), flush=True)
    print(forecast_summary.loc[forecast_summary.partition.eq('test')].to_string(index=False), flush=True)


def plot_cohort(output, history, sessions, summary, forecasts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'dynamic': '#186e9c', 'untrained_dynamic': '#999999',
              'recent_unit_rates': '#bc6522', 'context_unit_rates': '#9b8525',
              'population_rate': '#a74f6a', 'static_population_mean': '#39866a',
              'time_and_history': '#755799'}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].plot(history.epoch, history.forecast_nll, 'o-', color=colors['dynamic'])
    axes[0, 0].set(xlabel='Epoch', ylabel='Training Poisson NLL / neuron / bin',
                   title='Shared model · 1 s context → 200 ms forecast')
    for name, group in summary.groupby('representation'):
        axes[0, 1].plot(group.offset_s, group.balanced_accuracy, 'o-', color=colors[name],
                       label=name.replace('_', ' '), linewidth=2 if name == 'dynamic' else 1)
    axes[0, 1].set(title='Equal-session choice decoding', xlabel='Context end relative to choice (s)',
                   ylabel='Mean balanced accuracy', ylim=(.3, 1))
    axes[0, 1].legend(fontsize=7)
    for (animal, session), group in sessions.loc[sessions.representation.eq('dynamic')].groupby(['animal', 'session']):
        axes[1, 0].plot(group.offset_s, group.balanced_accuracy, 'o-', label=f'{animal} · {session[:10]}')
    axes[1, 0].set(title='Dynamic choice decoding by session', xlabel='Context end relative to choice (s)',
                   ylabel='Balanced accuracy', ylim=(.3, 1))
    axes[1, 0].legend(fontsize=8)
    for axis in [axes[0, 1], axes[1, 0]]:
        axis.axhline(.5, color='black', linestyle='--', linewidth=1)
        axis.axvline(0, color='black', linestyle=':', linewidth=1)
    values = forecasts.loc[forecasts.partition.eq('test')].pivot(index=['animal', 'session'], columns='representation', values='nll')
    order = ['forecast', 'shifted_dynamic', 'train_unit_mean', 'context_unit_mean', 'shrunk_context_mean']
    order = [name for name in order if name in values]
    for (animal, session), row in values.iterrows():
        axes[1, 1].plot(range(len(order)), row[order], 'o-', label=f'{animal} · {session[:10]}', alpha=.65)
    axes[1, 1].plot(range(len(order)), values[order].mean(), 'ko--', linewidth=2, label='Session mean')
    axes[1, 1].set_xticks(range(len(order)), [name.replace('_', '\n') for name in order], fontsize=8)
    axes[1, 1].set(title='Held-out forecasting (lower is better)', ylabel='Poisson NLL / neuron / bin')
    axes[1, 1].legend(fontsize=7)
    fig.savefig(output / 'cohort_summary.png', dpi=170)
    plt.close(fig)
