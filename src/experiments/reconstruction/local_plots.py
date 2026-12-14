"""Reconstruction fidelity and population-versus-local pathway diagnostics."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(cfg, records, output, history, summary, ablations, unit_table):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    source = Path(cfg.data_run)
    previous_history = pd.read_csv(source / 'training.csv')
    keys = list(records)
    dates = [key[7:17] for key in keys]
    active = summary.loc[summary.cohort.eq('active_1hz')].set_index(['recording_id', 'variant'])
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].plot(previous_history.epoch, previous_history.reconstruction_nll, 'o-', color='#c9854d', label='Previous: population only')
    axes[0, 0].plot(history.epoch, history.reconstruction_nll, 'o-', color='#277f82', label='Population + local')
    axes[0, 0].set(xlabel='Epoch', ylabel='Training Poisson NLL / unit / 20-ms bin', title='A. Reconstruction training')
    axes[0, 0].legend(frameon=False)
    for name, color in [('population', '#5778a7'), ('local', '#277f82')]:
        selected = history.loc[history.geometry_active]
        axes[0, 1].plot(selected.epoch, selected[name + '_ranking_accuracy'], 'o-', color=color, label=name.capitalize())
    axes[0, 1].set(xlabel='Epoch', ylabel='Swap-harm ordering agreement', ylim=(0, 1.03), title='B. Geometry ordering (gaps: no eligible comparisons)')
    axes[0, 1].legend(frameon=False)
    for ax, metric, multiplier, title, ylabel in [
        (axes[1, 0], 'trial_rate_r_median', 1, 'C. Trial-to-trial firing-rate reconstruction', 'Median per-neuron correlation'),
        (axes[1, 1], 'trial_shape_r2_median', 100, 'D. Trial-specific timing / shape reconstruction', 'Median temporal variance captured (%)'),
    ]:
        for offset, variant, label, color in [(-.18, 'previous_population_only', 'Previous', '#c9854d'),
                                             (.18, 'full', 'Population + local', '#277f82')]:
            values = np.array([active.loc[(key, variant), metric] for key in keys]) * multiplier
            ax.bar(np.arange(4) + offset, values, width=.34, color=color, label=label)
            for i, value in enumerate(values):
                ax.annotate(f'{value:.2f}', (i + offset, value), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=9)
        ax.set(xticks=range(4), xticklabels=dates, ylabel=ylabel, title=title)
        ax.tick_params(axis='x', rotation=12, labelsize=9)
        ax.margins(y=.2)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle('Ten epochs · fixed neuron identities + 32D population + 8D neuron-by-trial state', fontsize=14)
    fig.text(.06, .015, 'Same 1,367 fitted trials and 1,134 CP/ACB SUA/MUA units. Bottom panels: 709 units with mean rate ≥1 Hz, evaluated in 100-ms bins.\n'
             'Timing metric removes each observed/predicted average profile and each trial’s mean rate separately; remaining variance includes spike noise.\n'
             'Previous model used mixed-session batches; the new model uses same-session batches to compare the same neurons across trials.', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, .95))
    fig.savefig(output / 'reconstruction_comparison.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for i, key in enumerate(keys):
        row = ablations.loc[key]
        names = ['population_mean', 'population_swapped', 'local_mean', 'local_swapped', 'both_swapped']
        values = [row[name + '_nll'] - row.full_nll for name in names]
        axes[0].plot(range(len(names)), values, 'o-', label=key[7:17])
    axes[0].axhline(0, color='gray', ls='--', lw=1)
    axes[0].set(xticks=range(5), xticklabels=['Mean\npopulation', 'Swap\npopulation', 'Mean\nlocal', 'Swap\nlocal', 'Swap\nboth'],
                ylabel='Increase in Poisson NLL / unit / 20-ms bin', title='A. Which information does reconstruction use?')
    axes[0].legend(frameon=False, fontsize=9)
    for offset, variant, label, color in [(-.25, 'full', 'Full model', '#277f82'),
                                        (0, 'population_mean', 'No trial-varying population state', '#5778a7'),
                                        (.25, 'local_mean', 'No trial-varying local state', '#c9854d')]:
        values = np.array([active.loc[(key, variant), 'trial_shape_r2_median'] * 100 for key in keys])
        axes[1].bar(np.arange(4) + offset, values, width=.24, label=label, color=color)
    axes[1].set(xticks=range(4), xticklabels=dates, ylabel='Median temporal variance captured (%)', title='B. Contributions to trial-specific timing / shape')
    axes[1].tick_params(axis='x', rotation=12, labelsize=9)
    highest = active.loc[(slice(None), 'full'), 'trial_shape_r2_median'].max() * 100
    axes[1].set_ylim(-.7, highest * 1.45)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle('Pathway controls on every fitted trial · weights remain fixed', fontsize=14)
    fig.text(.06, .015, 'Population interventions change both the direct decoder input and population conditioning of the local code.\n'
             'Local activity features are computed before cross-neuron attention, so mean population removes access to other neurons’ trial-varying activity.\n'
             'Local interventions hold population state fixed. Swaps use the same neuron in a different trial from the same session.\n'
             'These interventions test model reliance; correlated codes and atypical input combinations limit causal interpretation.', fontsize=9)
    fig.tight_layout(rect=(0, .17, 1, .93))
    fig.savefig(output / 'population_local_ablations.png', dpi=180)
    plt.close(fig)

    key = keys[0]
    record = records[key]
    metadata = unit_table.loc[unit_table.recording_id.eq(key) & unit_table.variant.eq('full') & unit_table.observed_mean_hz.ge(1)]
    typical = int(metadata.loc[(metadata.trial_shape_r2 - metadata.trial_shape_r2.median()).abs().idxmin(), 'unit_id'])
    selected_ids = list(dict.fromkeys([132, 402, typical]))
    selected_ids = [unit_id for unit_id in selected_ids if unit_id in record['units'].id.to_list()]
    factor = round(.1 / cfg.bin_size_s)
    arrays = {}
    for name, counts in [('Observed', record['counts']),
                         ('Population + local', np.load(output / 'cache' / f'{key}_reconstructed_counts.npy')),
                         ('Previous population only', np.load(source / 'cache' / f'{key}_reconstructed_counts.npy'))]:
        arrays[name] = counts.reshape(*counts.shape[:2], counts.shape[-1] // factor, factor).sum(-1) / .1
    times = np.arange(arrays['Observed'].shape[-1]) * .1 - cfg.seconds_each_side + .05
    shown = np.linspace(0, len(record['counts']) - 1, 40).round().astype(int)
    fig = plt.figure(figsize=(14, 12))
    grid = fig.add_gridspec(4, 2 * len(selected_ids), width_ratios=[1, .045] * len(selected_ids),
                            left=.06, right=.96, bottom=.1, top=.88, hspace=.5, wspace=.55)
    selections = []
    for column, unit_id in enumerate(selected_ids):
        unit = int(np.flatnonzero(record['units'].id.eq(unit_id))[0])
        ax = fig.add_subplot(grid[0, 2 * column])
        for name, color in [('Observed', '#273544'), ('Population + local', '#277f82'), ('Previous population only', '#c9854d')]:
            ax.plot(times, arrays[name][:, unit].mean(0), color=color, label=name, lw=1.8)
        ax.axvline(0, color='gray', lw=.8, ls=':')
        label = 'Prior strong trial example' if unit_id == 132 else ('Prior typical average example' if unit_id == 402 else 'Typical new timing fit')
        ax.set(title=f'Unit {unit_id} · {label}\nAverage response', xlabel='Time from cue (s)', ylim=(0, None))
        if column == 0:
            ax.set_ylabel('Firing rate (Hz)')
            ax.legend(frameon=False, fontsize=7)
        high = max(array[shown, unit].max() for array in arrays.values())
        for row, (name, array) in enumerate(arrays.items(), start=1):
            ax = fig.add_subplot(grid[row, 2 * column])
            image = ax.imshow(array[shown, unit], aspect='auto', origin='lower', interpolation='nearest', cmap='magma',
                              vmin=0, vmax=high, extent=(-cfg.seconds_each_side, cfg.seconds_each_side, -.5, len(shown) - .5))
            ax.axvline(0, color='white', lw=.8, ls=':')
            ax.set(title=name, xlabel='Time from cue (s)', yticks=[0, 13, 26, 39], yticklabels=shown[[0, 13, 26, 39]] + 1)
            if column == 0:
                ax.set_ylabel('Chronological eligible trial')
        fig.colorbar(image, cax=fig.add_subplot(grid[1:, 2 * column + 1]),
                     label='Hz' if column == len(selected_ids) - 1 else '')
        selections.append(dict(recording_id=key, unit_id=unit_id, selection=label))
    pd.DataFrame(selections).to_csv(output / 'example_selection.csv', index=False)
    fig.suptitle(f'{key[7:17]} · Observed versus reconstructed neuron responses', fontsize=16)
    fig.text(.06, .025, 'Average profiles use every trial. Heatmaps show 40 evenly spaced trials with 100-ms bins and a common color scale per neuron.\n'
             'Examples include two units from the prior audit and a unit near the new median timing-variation score. All are fitted trials.\n'
             'Reconstructions are expected spike counts; matching individual stochastic spikes is not assumed.', fontsize=9)
    fig.savefig(output / 'response_examples.png', dpi=180)
    plt.close(fig)
