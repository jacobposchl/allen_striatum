"""Animal-balanced pause prediction scores, uncertainty, calibration, and timelines."""
from itertools import product
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from src.data.io import resolve
from src.experiments.responses.shape_next_choice import loss

MODELS = ['constant', 'toolkit', 'behavior', 'rate', 'shape']
LABELS = dict(constant='Constant', toolkit='Toolkit history', behavior='Behavior',
              rate='Behavior + rate', shape='Behavior + rate + shape')
COLORS = dict(behavior='#777777', rate='#c78b43', shape='#397cad')
CONTRASTS = dict(rate_gain=('behavior', 'rate'), shape_gain=('rate', 'shape'),
                 all_neural_gain=('behavior', 'shape'))


def summarize(predictions, audit, cfg):
    output = resolve(cfg.output)
    rng = np.random.default_rng(cfg.seed)
    metrics, trials, records = [], [], []
    for (animal, recording), group in predictions.groupby(['animal', 'recording_file']):
        group = group.copy()
        y = group.target_nonresponse.to_numpy()
        trial = group.groupby(['index', 'source_trial_row', 'target_nonresponse']).size().reset_index(name='repeats')
        for model in MODELS:
            probability = group[model].to_numpy()
            group[f'{model}_loss'] = loss(y, probability)
            group[f'{model}_brier'] = (y - probability) ** 2
            trial[f'{model}_loss'] = group.groupby('index')[f'{model}_loss'].mean().reindex(trial['index']).to_numpy()
            trial[f'{model}_brier'] = group.groupby('index')[f'{model}_brier'].mean().reindex(trial['index']).to_numpy()
            auc = [roc_auc_score(frame.target_nonresponse, frame[model])
                   for _, frame in group.groupby('repeat') if frame.target_nonresponse.nunique() == 2]
            ap = [average_precision_score(frame.target_nonresponse, frame[model])
                  for _, frame in group.groupby('repeat') if frame.target_nonresponse.nunique() == 2]
            metrics.append(dict(animal=animal, recording_file=recording, model=model,
                log_loss=trial[f'{model}_loss'].mean(), brier=trial[f'{model}_brier'].mean(),
                auc=np.mean(auc) if auc else np.nan, average_precision=np.mean(ap) if ap else np.nan,
                prevalence=trial.target_nonresponse.mean(),
                onset_loss=group.loc[group.target_nonresponse == 1, f'{model}_loss'].mean(),
                continued_response_loss=group.loc[group.target_nonresponse == 0, f'{model}_loss'].mean()))
        record = dict(animal=animal, recording_file=recording)
        blocks = trial.source_trial_row.to_numpy() // cfg.cv_block_trials
        for name, (base, added) in CONTRASTS.items():
            trial[name] = trial[f'{base}_loss'] - trial[f'{added}_loss']
            record[name] = trial[name].mean()
            block = trial.groupby(blocks)[name].agg(['sum', 'count'])
            draw = rng.integers(len(block), size=(cfg.bootstrap_repeats, len(block)))
            means = block['sum'].to_numpy()[draw].sum(axis=1) / block['count'].to_numpy()[draw].sum(axis=1)
            record[f'{name}_low'], record[f'{name}_high'] = np.quantile(means, [.025, .975])
        trials.append(trial.assign(animal=animal, recording_file=recording))
        records.append(record)
    metrics, trials = pd.DataFrame(metrics), pd.concat(trials, ignore_index=True)
    records = audit.merge(pd.DataFrame(records), on=['animal', 'recording_file'], validate='one_to_one')
    animals = []
    for animal, group in records.groupby('animal'):
        row = dict(animal=animal, recordings=len(group), transitions=group.eligible_transitions.sum(),
                   pause_onsets=group.eligible_pause_onsets.sum(), units=group.eligible_units.sum())
        for name in CONTRASTS:
            distributions = []
            for recording in group.recording_file:
                frame = trials[trials.recording_file == recording]
                block = frame.groupby(frame.source_trial_row // cfg.cv_block_trials)[name].agg(['sum', 'count'])
                draw = rng.integers(len(block), size=(cfg.bootstrap_repeats, len(block)))
                distributions.append(block['sum'].to_numpy()[draw].sum(axis=1)
                                     / block['count'].to_numpy()[draw].sum(axis=1))
            row[name] = group[name].mean()
            row[f'{name}_low'], row[f'{name}_high'] = np.quantile(np.mean(distributions, axis=0), [.025, .975])
        animals.append(row)
    animals = pd.DataFrame(animals)
    population = []
    for name in CONTRASTS:
        values = animals[name].to_numpy()
        draw = np.array(list(product(range(len(values)), repeat=len(values))))
        means = values[draw].mean(axis=1)
        signs = np.array(list(product([-1, 1], repeat=len(values))))
        population.append(dict(comparison=name, gain_nats=values.mean(),
            animal_bootstrap_low=np.quantile(means, .025), animal_bootstrap_high=np.quantile(means, .975),
            animal_sign_p=np.mean(abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12),
            positive_animals=int((values > 0).sum()), animals=len(values)))
    population = pd.DataFrame(population)
    animal_metrics = metrics.groupby(['animal', 'model']).mean(numeric_only=True).reset_index()
    metrics.to_csv(output / 'recording_metrics.csv', index=False)
    animal_metrics.to_csv(output / 'animal_metrics.csv', index=False)
    animal_metrics.groupby('model').mean(numeric_only=True).drop(columns='animal').to_csv(output / 'population_metrics.csv')
    records.to_csv(output / 'recording_results.csv', index=False)
    animals.to_csv(output / 'animal_results.csv', index=False)
    population.to_csv(output / 'population_results.csv', index=False)
    trials.to_csv(output / 'trial_gains.csv', index=False)
    return animals, population, animal_metrics


def performance_figure(animals, animal_metrics, predictions, cfg):
    output = resolve(cfg.output)
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.9), gridspec_kw={'height_ratios': [.9, 1.1]})
    comparisons = [('rate_gain', 'Rate + amplitude', COLORS['rate']),
                   ('shape_gain', 'Additional shape', COLORS['shape']),
                   ('all_neural_gain', 'All neural features', '#545454')]
    calibration = []
    for column, row in enumerate(animals.itertuples()):
        ax = axes[0, column]
        for index, (name, label, color) in enumerate(comparisons):
            ax.plot([getattr(row, name + '_low'), getattr(row, name + '_high')], [index, index], color=color, lw=1.6)
            ax.scatter(getattr(row, name), index, color=color, s=30)
        ax.axvline(0, color='#aaaaaa', lw=.8)
        ax.set(yticks=range(3), yticklabels=[x[1] for x in comparisons] if column == 0 else [],
               xlabel='Held-out gain (nats / trial)', ylim=(2.6, -.6),
               title=f'{row.animal} · {row.pause_onsets} onsets / {row.transitions} trials')
        ax.grid(axis='x', alpha=.15)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        # Probabilities averaged over repeats are visualization only. Primary
        # scores above average losses of separately fitted models.
        group = predictions[predictions.animal == row.animal].groupby(
            ['recording_file', 'source_trial_row']).mean(numeric_only=True)
        ax = axes[1, column]
        maximum = .1
        for model in ['behavior', 'rate', 'shape']:
            bins = pd.qcut(group[model].rank(method='first'), q=5, labels=False)
            means = group.groupby(bins)[[model, 'target_nonresponse']].mean()
            ax.plot(means[model], means.target_nonresponse, 'o-', lw=1.2, markersize=4,
                    color=COLORS[model], label=LABELS[model])
            maximum = max(maximum, means.to_numpy().max() * 1.1)
            for index, mean in means.iterrows():
                calibration.append(dict(animal=row.animal, model=model, bin=index,
                    predicted=mean[model], observed=mean.target_nonresponse, trials=int((bins == index).sum())))
        ax.plot([0, maximum], [0, maximum], '--', color='#bbbbbb', lw=.8)
        ax.set(xlim=(0, maximum), ylim=(0, maximum), xlabel='Predicted pause probability',
               ylabel='Observed pause fraction' if column == 0 else '')
        ax.spines[['right', 'top']].set_visible(False)
    axes[1, -1].legend(frameon=False, fontsize=8, loc='upper left')
    low = min(ax.get_xlim()[0] for ax in axes[0])
    high = max(ax.get_xlim()[1] for ax in axes[0])
    for ax in axes[0]:
        ax.set_xlim(low, high)
    fig.tight_layout(w_pad=1.2, h_pad=1.3)
    fig.savefig(output / 'nonresponse_prediction.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(calibration).to_csv(output / 'calibration.csv', index=False)


def timeline_figure(predictions, cfg):
    fig, axes = plt.subplots(4, 1, figsize=(13, 6.8))
    for ax, (animal, frame) in zip(axes, predictions.groupby('animal')):
        record = frame.groupby('recording_file').source_trial_row.nunique().idxmax()
        group = frame[frame.recording_file == record].groupby('source_trial_row').mean(numeric_only=True)
        for model in ['behavior', 'rate', 'shape']:
            ax.plot(group.index + 1, group[model], lw=1, color=COLORS[model], label=LABELS[model])
        for index, onset in enumerate(group.index[group.target_nonresponse == 1]):
            ax.axvline(onset + 1, color='#333333', alpha=.25, lw=.7,
                       label='Upcoming pause' if index == 0 else None)
        ax.set(title=f'{animal} · {record.split("_")[1]}', ylabel='P(next no response)',
               xlabel='Current trial', xlim=(0, group.index.max() + 2), ylim=(0, max(.1, group[MODELS[2:]].max().max() * 1.06)))
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc='upper left')
    fig.tight_layout(h_pad=.8)
    fig.savefig(resolve(cfg.output) / 'pause_prediction_timelines.png', dpi=180)
    plt.close(fig)


def report(cfg):
    output = resolve(cfg.output)
    cohort = pd.read_csv(resolve(cfg.cohort))
    names = sorted(cohort.recording_file.unique())
    def collect(suffix):
        return pd.concat([pd.read_csv(output / f'{name}_{suffix}.csv') for name in names], ignore_index=True)
    predictions, audit, tuning = collect('predictions'), collect('audit'), collect('tuning')
    audit.to_csv(output / 'cohort_audit.csv', index=False)
    animals, population, metrics = summarize(predictions, audit, cfg)
    selection = tuning.groupby(['animal', 'model', 'selected_features']).size().rename('folds').reset_index()
    selection.to_csv(output / 'feature_selection.csv', index=False)
    performance_figure(animals, metrics, predictions, cfg)
    timeline_figure(predictions, cfg)
    print(animals.to_string(index=False), flush=True)
    print(population.to_string(index=False), flush=True)
    print(metrics.groupby('model')[['log_loss', 'brier', 'auc', 'average_precision']].mean().to_string(), flush=True)
    print(selection.to_string(index=False), flush=True)

