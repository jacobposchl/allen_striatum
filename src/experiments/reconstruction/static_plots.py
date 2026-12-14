"""Static-code reconstruction comparisons and population-state dependence."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(cfg, records, output, history, summary, ablations, unit_table):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    keys = list(records)
    dates = [key[7:17] for key in keys]
    active = summary.loc[summary.cohort.eq('active_1hz')].set_index(['recording_id', 'variant'])
    variants = [('original_population_only', 'Original population only', '#c9854d'),
                ('activity_code', 'Activity-derived local code', '#8f7ca8'),
                ('full', 'Static learned neuron code', '#277f82')]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for frame, label, color in [(pd.read_csv(Path(cfg.data_run) / 'training.csv'), variants[0][1], variants[0][2]),
                                (pd.read_csv(Path(cfg.activity_code_run) / 'training.csv'), variants[1][1], variants[1][2]),
                                (history, variants[2][1], variants[2][2])]:
        axes[0, 0].plot(frame.epoch, frame.reconstruction_nll, 'o-', color=color, label=label)
    axes[0, 0].set(xlabel='Epoch', ylabel='Training Poisson NLL / unit / 20-ms bin', title='A. Reconstruction learning')
    axes[0, 0].legend(frameon=False, fontsize=9)
    selected = history.loc[history.geometry_active]
    for name, color in [('population', '#5778a7'), ('response', '#277f82')]:
        axes[0, 1].plot(selected.epoch, selected[name + '_ranking_accuracy'], 'o-', color=color, label=name.capitalize())
    axes[0, 1].set(xlabel='Epoch', ylabel='Swap-harm ordering agreement', ylim=(0, 1.03), title='B. Population and neuron-response geometry')
    axes[0, 1].legend(frameon=False)
    for ax, metric, multiplier, title, ylabel in [
        (axes[1, 0], 'trial_rate_r_median', 1, 'C. Trial-to-trial firing-rate reconstruction', 'Median per-neuron correlation'),
        (axes[1, 1], 'trial_shape_r2_median', 100, 'D. Trial-specific timing / shape reconstruction', 'Median temporal variance captured (%)'),
    ]:
        for offset, (variant, label, color) in zip([-.25, 0, .25], variants):
            values = np.array([active.loc[(key, variant), metric] for key in keys]) * multiplier
            ax.bar(np.arange(4) + offset, values, width=.24, color=color, label=label)
            for i, value in enumerate(values):
                ax.annotate(f'{value:.2f}', (i + offset, value), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
        ax.set(xticks=range(4), xticklabels=dates, ylabel=ylabel, title=title)
        ax.tick_params(axis='x', rotation=12, labelsize=9)
        ax.margins(y=.18)
    fig.suptitle('Ten epochs · one learned 8D code per neuron · population state carries all trial variation', fontsize=14)
    fig.text(.055, .015, 'Same 1,367 fitted trials / 1,134 CP/ACB SUA/MUA units. Bottom: 709 units with mean rate ≥1 Hz; 100-ms evaluation bins.\n'
             'Temporal variance removes observed/predicted average profiles and trial mean rates separately; it includes spike noise.\n'
             'All are full-input reconstruction models. Static codes are learned across trials; the new decoder has no direct local-activity input.', fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(output / 'static_code_comparison.png', dpi=180)
    plt.close(fig)

    previous_ablations = pd.read_csv(Path(cfg.activity_code_run) / 'ablation_summary.csv').set_index('recording_id')
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for offset, source, label, color in [(-.18, previous_ablations, 'Activity-derived local code', '#8f7ca8'),
                                       (.18, ablations, 'Static learned neuron code', '#277f82')]:
        values = [source.loc[key, 'population_mean_nll'] - source.loc[key, 'full_nll'] for key in keys]
        axes[0].bar(np.arange(4) + offset, values, width=.34, color=color, label=label)
    axes[0].axhline(0, color='gray', ls='--', lw=.8)
    axes[0].set(xticks=range(4), xticklabels=dates, ylabel='Increase in Poisson NLL / unit / 20-ms bin',
                title='A. Remove trial-varying population context')
    axes[0].legend(frameon=False, fontsize=9)
    for offset, variant, label, color in [(-.25, 'full', 'Full static-code model', '#277f82'),
                                        (0, 'population_mean', 'Population fixed at mean', '#5778a7'),
                                        (.25, 'gain_codes_mean', 'Mean neuron code in response mapping', '#c9854d')]:
        values = [active.loc[(key, variant), 'trial_shape_r2_median'] * 100 for key in keys]
        axes[1].bar(np.arange(4) + offset, values, width=.24, color=color, label=label)
    axes[1].set(xticks=range(4), xticklabels=dates, ylabel='Median temporal variance captured (%)', title='B. Contributions to temporal reconstruction')
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].margins(y=.35)
    for ax in axes:
        ax.tick_params(axis='x', rotation=12, labelsize=9)
    fig.suptitle('Population dependence with fixed learned neuron codes · no refitting during controls', fontsize=14)
    fig.text(.055, .015, 'Population mean is the same vector for all trials in that session. Static model responses must then be identical across trials for each neuron.\n'
             'Response-mapping control replaces only the code used to weight population features; it keeps the neuron’s baseline response unchanged.\n'
             'These are interventions on the fitted decoder. They measure model reliance, not a causal effect in the neural circuit.', fontsize=9)
    fig.tight_layout(rect=(0, .14, 1, .93))
    fig.savefig(output / 'population_dependence.png', dpi=180)
    plt.close(fig)

    key = keys[0]
    record = records[key]
    metrics = unit_table.loc[unit_table.recording_id.eq(key) & unit_table.variant.eq('full') & unit_table.observed_mean_hz.ge(1)]
    typical = int(metrics.loc[(metrics.trial_shape_r2 - metrics.trial_shape_r2.median()).abs().idxmin(), 'unit_id'])
    selected_ids = [unit for unit in dict.fromkeys([132, 402, typical]) if unit in record['units'].id.to_list()]
    raw = dict(Observed=record['counts'], Static=np.load(output / 'cache' / f'{key}_reconstructed_counts.npy'))
    # Mean-state reconstruction is constant across trials; recover it for display from the saved checkpoint.
    import torch
    from src.models.static_neuron_reconstruction import StaticNeuronReconstruction
    checkpoint = torch.load(output / 'checkpoint.pt', map_location='cpu', weights_only=False)
    model = StaticNeuronReconstruction(**checkpoint['config']['model']).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    state = np.load(output / 'dynamic_latents.npy')[:len(record['counts'])].mean(0)
    with torch.inference_mode():
        identity = record['identities']
        codes = model.neuron_codes(checkpoint['unit_indices'][key])
        prediction = model.decode(identity, codes, torch.from_numpy(state).expand(len(identity), -1)).numpy()
    raw['Population fixed at mean'] = np.broadcast_to(prediction, raw['Static'].shape)
    factor = round(.1 / cfg.bin_size_s)
    arrays = {name: values.reshape(*values.shape[:2], values.shape[-1] // factor, factor).sum(-1) / .1 for name, values in raw.items()}
    times = np.arange(arrays['Observed'].shape[-1]) * .1 - cfg.seconds_each_side + .05
    shown = np.linspace(0, len(record['counts']) - 1, 40).round().astype(int)
    fig = plt.figure(figsize=(14, 12))
    grid = fig.add_gridspec(4, 2 * len(selected_ids), width_ratios=[1, .045] * len(selected_ids),
                            left=.06, right=.96, bottom=.1, top=.88, hspace=.5, wspace=.55)
    selections = []
    for column, unit_id in enumerate(selected_ids):
        unit = int(np.flatnonzero(record['units'].id.eq(unit_id))[0])
        ax = fig.add_subplot(grid[0, 2 * column])
        for (name, value), color in zip(arrays.items(), ['#273544', '#277f82', '#5778a7']):
            ax.plot(times, value[:, unit].mean(0), lw=1.8, color=color, label=name)
        ax.axvline(0, color='gray', ls=':', lw=.8)
        description = 'Prior strong trial example' if unit_id == 132 else ('Prior typical average example' if unit_id == 402 else 'Typical new timing fit')
        ax.set(title=f'Unit {unit_id} · {description}\nAverage response', xlabel='Time from cue (s)', ylim=(0, None))
        if column == 0:
            ax.set_ylabel('Firing rate (Hz)')
            ax.legend(frameon=False, fontsize=7)
        maximum = max(value[shown, unit].max() for value in arrays.values())
        for row, (name, value) in enumerate(arrays.items(), start=1):
            ax = fig.add_subplot(grid[row, 2 * column])
            image = ax.imshow(value[shown, unit], origin='lower', aspect='auto', interpolation='nearest', cmap='magma',
                              vmin=0, vmax=maximum, extent=(-cfg.seconds_each_side, cfg.seconds_each_side, -.5, 39.5))
            ax.axvline(0, color='white', ls=':', lw=.8)
            ax.set(title=name, xlabel='Time from cue (s)', yticks=[0, 13, 26, 39], yticklabels=shown[[0, 13, 26, 39]] + 1)
            if column == 0:
                ax.set_ylabel('Chronological eligible trial')
        fig.colorbar(image, cax=fig.add_subplot(grid[1:, 2 * column + 1]), label='Hz' if column == len(selected_ids) - 1 else '')
        selections.append(dict(recording_id=key, unit_id=unit_id, selection=description))
    pd.DataFrame(selections).to_csv(output / 'example_selection.csv', index=False)
    fig.suptitle(f'{key[7:17]} · Static neuron code, variable population state', fontsize=16)
    fig.text(.06, .025, 'All fitted trials contribute to average profiles. Heatmaps show 40 evenly spaced trials, 100-ms bins, and one color scale per neuron.\n'
             'Bottom row fixes population state at its session mean while retaining each neuron’s learned static code.\n'
             'Units 132 and 402 were selected in the preceding audits; the third example is near the new median temporal-variation score.', fontsize=9)
    fig.savefig(output / 'response_examples.png', dpi=180)
    plt.close(fig)
