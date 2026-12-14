"""Matched-bin GLM benchmark figures and a local presentation gallery."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = dict(reconstruction='Reconstruction model', behavior='Behavior GLM',
             population='Population GLM', condition_mean='Condition-average response',
             neuron_mean='Neuron-average response', baseline_only='Baseline only')
COLORS = dict(reconstruction='#7b3294', behavior='#0072b2', population='#d55e00',
              condition_mean='#777777', neuron_mean='#999999', baseline_only='#bbbbbb')


def summary_figure(cfg, output, summary, units):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = axes[0]
    names = ['reconstruction', 'behavior', 'population', 'condition_mean', 'neuron_mean']
    table = summary[summary.group.eq('all')].set_index('model')
    for i, name in enumerate(names):
        row = table.loc[name]
        difference = row.mse_minus_reconstruction
        ax.errorbar(difference, i, xerr=[[difference - row.difference_ci_low],
                    [row.difference_ci_high - difference]], fmt='o', capsize=3, color=COLORS[name])
    ax.set_yticks(range(len(names)), [f'{NAMES[n]} ({table.loc[n, "normalized_mse"]:.3f})' for n in names], fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color='#999999', ls='--', lw=1)
    ax.set_xlabel('Hidden-bin MSE minus reconstruction-model MSE\nPositive: reconstruction model has lower error')
    ax.set_title('Paired differences · mean MSE in parentheses')
    pivot = units.pivot(index='unit_id', columns='model', values='normalized_mse')
    for ax, name in zip(axes[1:], ['behavior', 'population']):
        x, y = pivot[name].to_numpy(), pivot.reconstruction.to_numpy()
        ax.scatter(x, y, s=17, color=COLORS[name], alpha=.65, linewidths=0)
        low = 0
        high = max(x.max(), y.max()) * 1.2
        ax.plot([low, high], [low, high], '--', color='#777777', lw=1)
        ax.set_xlim(low, high); ax.set_ylim(low, high)
        ax.set_xlabel(NAMES[name] + ' error')
        ax.set_ylabel('Reconstruction model error')
        ax.set_title(f'Model lower error in {(y < x).mean():.1%} of neurons')
        ax.text(.04, .94, 'One point = neuron\nBelow line: reconstruction model better',
                va='top', transform=ax.transAxes, fontsize=9)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · Reconstruction model versus Poisson GLMs', fontsize=17)
    split = pd.read_csv(output / 'selection_splits.csv')
    fig.text(.5, .015, f'{len(pivot)} neurons · {split.split.eq("validation").sum()} held-out trials · matched masks · 100-ms bins · −0.5 to +3 s from bout onset\n'
             f'GLM settings selected by {cfg.inner_folds}-fold time-block CV inside {split.split.eq("train").sum()} training trials. Error bars: 95% time-block bootstrap intervals.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(output / 'glm_reconstruction_comparison.png', dpi=cfg.dpi)
    plt.close(fig)


def subgroup_figure(cfg, output, summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    names = ['reconstruction', 'behavior', 'population', 'condition_mean']
    for ax, group, title in zip(axes, ['all', 'infrequent', 'low_rate'],
            ['All neurons', 'Activity concentrated in fewer trials', 'Lowest firing-rate quartile']):
        table = summary[summary.group.eq(group)].set_index('model')
        for i, name in enumerate(names):
            row = table.loc[name]
            ax.errorbar(i, row.mse_minus_reconstruction,
                        yerr=[[row.mse_minus_reconstruction - row.difference_ci_low],
                              [row.difference_ci_high - row.mse_minus_reconstruction]],
                        fmt='o', color=COLORS[name], capsize=4)
        ax.axhline(0, color='#888888', ls='--', lw=1)
        ax.set_xticks(range(len(names)), ['Reconstruction', 'Behavior\nGLM', 'Population\nGLM', 'Condition\nmean'], fontsize=9)
        ax.set_title(title + f'\n{int(table.iloc[0].neurons)} neurons', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Masked-bin MSE minus reconstruction-model MSE\nPositive: reconstruction model has lower error')
    fig.suptitle('Paired comparison, including infrequent and low-rate neurons', fontsize=16)
    fig.text(.5, .015, 'Groups defined from training spikes only. Error bars resample the same held-out recording-time blocks for every model.\n'
             'Infrequent group: top quartile of the fraction of spikes concentrated in the most active 10% of training trials.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .92))
    fig.savefig(output / 'glm_sparse_neuron_comparison.png', dpi=cfg.dpi)
    plt.close(fig)


def example_figure(cfg, output, data, trials, units, unit_id):
    matches = np.flatnonzero(units.id.to_numpy() == unit_id)
    if len(matches) != 1:
        raise ValueError(f'Example unit {unit_id} is missing or ambiguous')
    index = int(matches[0])
    names = ['observed', 'behavior', 'population', 'reconstruction']
    conditions = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    fig, axes = plt.subplots(4, 4, figsize=(14, 10.5), sharex=True)
    cmap = plt.get_cmap('RdBu_r').copy()
    for row, condition in enumerate(conditions):
        selected = np.flatnonzero(trials.condition.eq(condition))
        for col, name in enumerate(names):
            ax = axes[row, col]
            values = data[name][selected, index]
            image = ax.imshow(values, cmap=cmap, vmin=-2.5, vmax=2.5, aspect='auto',
                              extent=(-.5, 3., len(selected) - .5, -.5), interpolation='nearest')
            ax.axvline(0, color='#00a020', lw=1.3)
            ax.plot(trials.iloc[selected].bout_duration_s, np.arange(len(selected)), color='#9929ad', lw=1.2)
            ax.set_xlim(-.5, 3.)
            tick = np.unique(np.linspace(0, len(selected) - 1, min(len(selected), 3)).round().astype(int))
            ax.set_yticks(tick, (trials.iloc[selected[tick]].stored_trial_index + 1).astype(int), fontsize=8)
            if col == 0:
                ax.set_ylabel(condition.replace('_', ' · ').title(), fontsize=10)
            if row == 0:
                ax.set_title('Observed spikes → rate' if name == 'observed' else NAMES[name], fontsize=11)
            if name != 'observed':
                mask = data['mask'][selected, index]
                error = ((values - data['observed'][selected, index]) ** 2)[mask].mean()
                ax.text(.98, .03, f'Hidden MSE {error:.2f}', transform=ax.transAxes, ha='right',
                        fontsize=8, bbox=dict(facecolor='white', alpha=.8, edgecolor='none', pad=2))
    unit = units.iloc[index]
    fig.suptitle(f'December 10 · Unit {unit_id} · {unit.ccf_acronym} · {unit.label}', fontsize=17, y=.99)
    fig.supxlabel('Time from lick-bout onset (s)', y=.06)
    fig.supylabel('Held-out trials · original trial number', x=.005)
    fig.subplots_adjust(left=.085, right=.92, top=.93, bottom=.12, hspace=.23, wspace=.2)
    cax = fig.add_axes([.94, .27, .012, .43])
    fig.colorbar(image, cax=cax, label='Baseline-relative rate / neuron scale')
    fig.text(.5, .015, 'All bins shown for context; errors use only the original masked bins. No across-trial smoothing.\n'
             'Green: bout onset. Purple: bout offset. Trials are ordered within condition; gaps in original trial numbers are compressed.',
             ha='center', fontsize=9)
    fig.savefig(output / f'unit_{unit_id}_glm_comparison.png', dpi=cfg.dpi)
    plt.close(fig)


def plot_results(cfg):
    output = Path(cfg.output)
    summary = pd.read_csv(output / 'summary.csv')
    unit_metrics = pd.read_csv(output / 'unit_metrics.csv')
    selected = pd.read_csv(output / 'selected_models.csv')
    trials = pd.read_csv(output / 'validation_trials.csv')
    units = pd.read_csv(output / 'units.csv')
    summary_figure(cfg, output, summary, unit_metrics)
    subgroup_figure(cfg, output, summary)
    with np.load(output / 'cache/validation_predictions.npz') as cache:
        data = {name: cache[name] for name in cache.files}
    for unit in cfg.example_units:
        example_figure(cfg, output, data, trials, units, unit)
    html = '<!doctype html><meta charset="utf-8"><title>GLM reconstruction benchmark</title>'
    html += '<style>body{font:17px system-ui;max-width:1500px;margin:35px auto;padding:0 25px;color:#222}img{width:100%}p{max-width:1100px;line-height:1.55}td,th{padding:8px;text-align:left}h2{margin-top:35px}</style>'
    html += '<h1>December 10 · GLM reconstruction benchmark</h1>'
    overall = summary[summary.group.eq('all')].set_index('model')
    neural = overall.loc['reconstruction', 'normalized_mse']
    behavior_gain = 1 - neural / overall.loc['behavior', 'normalized_mse']
    population_gain = 1 - neural / overall.loc['population', 'normalized_mse']
    html += f'<p>{len(units)} neurons · {len(trials)} held-out trials. Relative masked-bin MSE reduction for reconstruction: '
    html += f'{behavior_gain:.1%} versus the behavior GLM; {population_gain:.1%} versus the population GLM. '
    html += 'Positive values indicate lower reconstruction error; negative values indicate higher error.</p>'
    pivot = unit_metrics.pivot(index='unit_id', columns='model', values='normalized_mse')
    for mode in ('behavior', 'population'):
        row = overall.loc[mode]
        wins = int((pivot.reconstruction < pivot[mode]).sum())
        html += f'<p>Reconstruction has lower error in {wins}/{len(pivot)} neurons versus {NAMES[mode]}. '
        html += f'GLM minus reconstruction MSE: {row.mse_minus_reconstruction:.4f}; '
        html += f'95% paired time-block interval [{row.difference_ci_low:.4f}, {row.difference_ci_high:.4f}].</p>'
    table = summary[summary.group.eq('all')].set_index('model').loc[
        ['reconstruction', 'behavior', 'population', 'condition_mean', 'neuron_mean'],
        ['normalized_mse', 'median_within_condition_r2', 'median_trial_variation_r2']]
    table.index = [NAMES[n] for n in table.index]
    html += table.round(4).to_html(border=0)
    html += '<p>Lower masked-bin MSE is better. Within-condition R² measures error reduction relative to a training-derived '
    html += 'condition-average curve for each neuron; trial-variation R² uses the neuron’s overall training-average curve. '
    html += 'These scores include spike-count noise and are not estimates of a noise-free firing-rate ceiling.</p>'
    html += '<h2>Models and selection</h2>' + selected.round(5).to_html(index=False, border=0)
    html += '<p>Both baselines are neuron-specific Poisson GLMs with log links and ridge penalties. The behavior GLM uses '
    html += 'choice/outcome-specific cue, bout-onset, bout-offset and outcome kernels, bout occupancy, licking, running speed, '
    html += 'previous choice/reward, reward probabilities, pre-bout baseline activity, and recording-time interactions with '
    html += 'onset/offset kernels. Behavior labels are additional inputs not explicitly given to the reconstruction model.</p>'
    html += '<p>The population GLM uses training-fitted PCA scores of the masked population’s 20-ms baseline-relative activity '
    html += '(asinh transform), plus mask indicators. Scores interact with temporal bases to give each neuron trial-specific '
    html += 'response shapes. Its other inputs are the same within-window bout-event channels and baseline activity available '
    html += 'to the reconstruction model. This is a PCA-conditioned population GLM, not an exhaustive comparison against all '
    html += 'possible coupled or latent-variable GLMs. Hidden spike values are removed before feature construction; a poisoning '
    html += 'check verifies that changing them cannot change predictors.</p>'
    html += '<p>Selection grid: 5 or 10 temporal bases; 16 or 64 population PCs; ridge 0.01, 0.1, 1, or 10. '
    html += 'Three-fold recording-time-block CV uses only the original 444 training trials. Feature standardization and PCA '
    html += 'are fitted within each inner training fold. The original neural model’s outer-training baseline/scale convention '
    html += 'is retained throughout. Two training masks augment each training trial; GLM likelihood uses only hidden bins. '
    html += 'The criterion is mean inner held-out normalized MSE, with one global configuration selected per GLM.</p>'
    html += '<p>The Poisson objective is averaged over hidden bins per neuron and divided by that neuron’s training mean '
    html += 'count (floor 0.1) before adding the ridge penalty. Final fits use all 444 training trials. Original 79 validation '
    html += 'trials and original masks are unchanged. MSE uses identical normalization and equal-neuron weighting to the '
    html += 'neural checkpoint’s diagnostics. Confidence intervals resample the ten validation time blocks jointly. '
    html += 'The neural checkpoint was selected on this validation set; it is not an untouched test set.</p>'
    html += '<p>Supplementary Poisson deviance converts predictions back to rates and floors rates at 0.001 Hz; '
    html += 'negative-rate fractions are recorded per neuron. This matters because the reconstruction model predicts signed '
    html += 'rate changes and was trained with squared error, not a Poisson likelihood. Primary MSE uses its original, unclipped predictions.</p>'
    sections = [('glm_reconstruction_comparison.png', 'Matched-bin comparison'),
                ('glm_sparse_neuron_comparison.png', 'Infrequent and low-rate neurons')]
    sections += [(f'unit_{unit}_glm_comparison.png', f'Unit {unit}: observed and predicted trial responses') for unit in cfg.example_units]
    for file, title in sections:
        html += f'<h2>{title}</h2><a href="{file}"><img src="{file}"></a>'
    html += '<h2>Numerical results</h2>'
    for file in ['summary.csv', 'unit_metrics.csv', 'trial_metrics.csv', 'inner_cv_metrics.csv', 'selected_models.csv']:
        html += f'<p><a href="{file}">{file}</a></p>'
    (output / 'index.html').write_text(html)
