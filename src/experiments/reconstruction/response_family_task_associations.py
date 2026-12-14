"""Confusion matrices and descriptive task associations of population families."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, r2_score

from src.experiments.reconstruction.response_family_decoding import prepare, TARGETS, score
from src.experiments.reconstruction.conditional_group_plots import GROUP_COLORS


def confusion_plots(cfg, predictions, output):
    data = predictions[predictions.model.eq('neurons')]
    targets = ['outcome', 'choice', 'condition', 'next_choice', 'next_outcome',
               'previous_reward', 'previous_choice', 'reward_history', 'choice_history']
    records = []
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.06, wspace=.40, hspace=.57)
    for ax, target in zip(axes.flat, targets):
        frame = data[data.target.eq(target)]
        y, prediction = frame.observed.to_numpy(), frame.prediction.to_numpy()
        if target.endswith('_history'):
            ax.plot([0, 1], [0, 1], color='#aaaaaa', linestyle='--', linewidth=1)
            ax.scatter(y, prediction, color='#7b3294', alpha=.18, s=13, edgecolors='none')
            means = frame.groupby('observed').prediction.mean()
            ax.plot(means.index, means.values, 'o-', color='#41135a', linewidth=2, markersize=5)
            ax.set(xlabel='Observed history fraction', ylabel='Predicted history fraction',
                   xticks=np.arange(0, 1.01, .2), xlim=(-.05, 1.05))
            ax.set_title(f'{TARGETS[target]}\nR² = {r2_score(y, prediction):.2f} · n = {len(frame)}', fontsize=12)
            continue
        if target == 'condition':
            labels, names = [1, 3, 0, 2], ['Left\nreward', 'Right\nreward', 'Left\nomission', 'Right\nomission']
        elif target in ['choice', 'next_choice', 'previous_choice']:
            labels, names = [0, 1], ['Left', 'Right']
        else:
            labels, names = [1, 0], ['Reward', 'Omission']
        counts = confusion_matrix(y, prediction, labels=labels)
        fractions = counts / counts.sum(axis=1, keepdims=True)
        assert counts.sum() == len(frame) and np.allclose(fractions.sum(axis=1), 1)
        ax.imshow(fractions, vmin=0, vmax=1, cmap='Blues')
        for i, observed in enumerate(names):
            for j, predicted in enumerate(names):
                value = fractions[i, j]
                ax.text(j, i, f'{value:.0%}\n(n={counts[i, j]})', ha='center', va='center',
                        color='white' if value > .55 else '#172033', fontsize=11 if len(names) == 2 else 9)
                records.append(dict(target=target, observed=observed.replace('\n', ' '),
                                    predicted=predicted.replace('\n', ' '), count=int(counts[i, j]),
                                    fraction_of_observed_class=value))
        ax.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names,
               xlabel='Predicted', ylabel='Observed')
        ax.tick_params(labelsize=10)
        ax.set_title(f'{TARGETS[target]}\nBalanced accuracy {score(y, prediction, False):.1%} · n = {len(frame)}', fontsize=12)
    fig.suptitle('December 10 · What does the neuron-family decoder get right?', fontsize=21, y=.98)
    fig.text(.5, .94, 'Individual neuron families only · Held-out predictions from five blocked folds', ha='center', fontsize=13)
    fig.text(.5, .915, 'Matrix rows sum to 100%; counts in parentheses · History fractions retain their continuous regression predictions', ha='center', fontsize=11)
    fig.savefig(output / 'response_family_confusion_matrices.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / 'confusion_matrices.csv', index=False)


def family_associations(cfg, trials, frequencies, output):
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    names = ['Left reward', 'Right reward', 'Left omission', 'Right omission']
    condition = trials.condition.to_numpy()
    base = np.array([np.mean(condition == value) for value in conditions])
    # Preserve ties for the largest group rather than arbitrarily selecting argmax.
    winners = frequencies == frequencies.max(axis=1, keepdims=True)
    records, peak_records = [], []
    for k in range(6):
        threshold = np.quantile(frequencies[:, k], cfg.high_prevalence_quantile)
        selections = {'largest_family': winners[:, k],
                      'high_prevalence': frequencies[:, k] >= threshold,
                      'maximum_prevalence': frequencies[:, k] == frequencies[:, k].max()}
        for mode, selected in selections.items():
            for c, value in enumerate(conditions):
                count = int(np.sum(selected & (condition == value)))
                share = count / selected.sum() if selected.sum() else np.nan
                records.append(dict(family=f'R{k + 1}', selection=mode, condition=value,
                    selected_trials=int(selected.sum()), condition_trials=count, condition_share=share,
                    session_condition_share=base[c], enrichment=share / base[c],
                    prevalence_threshold=threshold if mode == 'high_prevalence' else np.nan))
        for row in np.flatnonzero(selections['maximum_prevalence']):
            peak_records.append(dict(family=f'R{k + 1}', stored_trial_index=int(trials.iloc[row].stored_trial_index),
                plotted_trial=row + 1, recording_minute=trials.iloc[row].onset_s / 60,
                condition=condition[row], fraction=frequencies[row, k],
                neurons=int(round(frequencies[row, k] * 318))))
    table = pd.DataFrame(records)
    table.to_csv(output / 'family_condition_associations.csv', index=False)
    pd.DataFrame(peak_records).to_csv(output / 'family_peak_trials.csv', index=False)
    prevalence = trials[['stored_trial_index', 'onset_s', 'condition', 'time_segment']].copy()
    for k in range(6):
        prevalence[f'R{k + 1}'] = frequencies[:, k]
    prevalence.to_csv(output / 'trial_family_prevalence.csv', index=False)
    prevalence.groupby('condition')[[f'R{k + 1}' for k in range(6)]].mean().to_csv(output / 'mean_prevalence_by_condition.csv')

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6))
    fig.subplots_adjust(left=.07, right=.99, top=.77, bottom=.19, wspace=.35)
    titles = ['When the family is largest', 'When its prevalence is high', 'High-prevalence enrichment']
    for ax, mode, field, title in zip(axes, ['largest_family', 'high_prevalence', 'high_prevalence'],
                                     ['condition_share', 'condition_share', 'enrichment'], titles):
        subset = table[table.selection.eq(mode)]
        values = subset.pivot(index='family', columns='condition', values=field).reindex(
            index=[f'R{k + 1}' for k in range(6)], columns=conditions).to_numpy()
        counts = subset.groupby('family').selected_trials.first()
        cmap = plt.get_cmap('Blues' if field == 'condition_share' else 'RdBu_r').copy()
        cmap.set_bad('#eeeeee')
        if field == 'condition_share':
            ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        else:
            ax.imshow(values, cmap=cmap, vmin=0, vmax=2, aspect='auto')
        for k in range(6):
            for c in range(4):
                value = values[k, c]
                label = '—' if not np.isfinite(value) else (f'{value:.0%}' if field == 'condition_share' else f'{value:.2f}×')
                contrast = np.isfinite(value) and (value > .55 if field == 'condition_share' else abs(value - 1) > .6)
                ax.text(c, k, label, ha='center', va='center', color='white' if contrast else '#172033', fontsize=12)
        ax.set(xticks=range(4), xticklabels=[value.replace(' ', '\n') for value in names],
               yticks=range(6), yticklabels=[f'R{k + 1}  (n={counts[f"R{k + 1}"]})' for k in range(6)])
        for k, tick in enumerate(ax.get_yticklabels()):
            tick.set_color(GROUP_COLORS[k])
            tick.set_fontweight('bold')
        ax.set_title(title, fontsize=14, pad=13)
        ax.tick_params(length=0)
    fig.suptitle('December 10 · Which trials accompany each response family?', fontsize=21, y=.97)
    fig.text(.5, .90, 'Prevalence = fraction of 318 neurons assigned to a family · High = top 10% of its trials, including ties', ha='center', fontsize=12)
    fig.text(.5, .85, 'Left and middle: trial-type composition · Right: composition divided by session frequency (1× = no enrichment)', ha='center', fontsize=11)
    fig.text(.5, .085, 'Session trial mix: ' + ' · '.join(f'{name} {value:.1%}' for name, value in zip(names, base)), ha='center', fontsize=11)
    fig.text(.5, .035, 'All 523 trials · Descriptive associations; recording time and bout duration are not controlled here', ha='center', fontsize=11)
    fig.savefig(output / 'response_family_trial_associations.png', dpi=cfg.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return table


def analyze(cfg):
    output = Path(cfg.output)
    predictions = pd.read_csv(output / 'predictions.csv')
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}):
        confusion_plots(cfg, predictions, output)
        trials, _, frequencies, _, _, _ = prepare(cfg)
        table = family_associations(cfg, trials, frequencies, output)
    page = output / 'index.html'
    html = page.read_text()
    html += '''<h2>Per-target confusion and regression plots</h2><p>These panels use only the individual-neuron family decoder. Matrix rows are observed classes; columns are predictions. Row percentages and raw counts use every outer-test prediction exactly once. Continuous history fractions are plotted without clipping or discretizing predictions; connected markers show their conditional mean.</p><img src="response_family_confusion_matrices.png" alt="Confusion matrices and continuous history predictions">
<h2>Which trial types accompany each family?</h2><p>Largest means the family has the highest neuron fraction on that trial. Ties count in each tied family. High prevalence means at or above the family’s session-wide 90th percentile, including ties. Enrichment divides selected-trial composition by the full-session condition frequency. These are descriptive, same-session associations, not time-matched tests or causal effects. Prevalence measures membership, not firing-rate magnitude. Families with no winning trials have undefined composition (gray), not zero probability.</p><img src="response_family_trial_associations.png" alt="Response-family task associations"><p><a href="confusion_matrices.csv">Confusion counts</a> · <a href="family_condition_associations.csv">Family contingency tables</a> · <a href="family_peak_trials.csv">Maximum-prevalence trials</a> · <a href="trial_family_prevalence.csv">Every trial’s family prevalence</a></p>'''
    page.write_text(html)
    print(table[table.selection.eq('largest_family')].to_string(index=False), flush=True)
    print(f'Completed association figures: {output}', flush=True)
