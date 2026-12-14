"""Cue and choice alignment of the same fast and slow response trials."""
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def draw(examples, results, times, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    examples = sorted(examples, key=lambda value: list(cfg.example_units).index(value[0].unit_index))
    fig, axes = plt.subplots(2, len(examples), figsize=(11, 6), layout='constrained')
    curves = []
    for column, (unit, cue, response, fast, slow, stats) in enumerate(examples):
        for row, (name, counts) in enumerate([('Go cue', cue), ('Choice lick', response)]):
            ax = axes[row, column]
            for label, group, color in [('Fast', fast, '#527e99'), ('Slow', slow, '#b8763d')]:
                rates = gaussian_filter1d(counts[group].astype(float) / cfg.bin_size_s,
                                         cfg.smoothing_s / cfg.bin_size_s, axis=1)
                mean = rates.mean(axis=0)
                sem = rates.std(axis=0, ddof=1) / np.sqrt(len(rates))
                ax.plot(times, mean, color=color, lw=1.8, label=label)
                ax.fill_between(times, np.maximum(mean - sem, 0), mean + sem, color=color, alpha=.15)
                curves.extend(dict(unit_index=unit.unit_index, alignment=name, group=label,
                                   time_s=time, rate_hz=rate, sem_hz=error, trials=len(group))
                              for time, rate, error in zip(times, mean, sem))
            ax.axvline(0, color='.4', lw=.8)
            ax.set(xlabel=f'Time from {name.lower()} (s)', ylabel='Firing rate (Hz)',
                   xlim=(-.5, 1.5 if unit.unit_index in [238, 239] else 4), ylim=(0, None))
            ax.grid(alpha=.12)
            if row == 0:
                label = 'Untagged' if unit.label == 'Unlabeled' else unit.label
                ax.set_title(f'Unit {unit.unit_index} · {label} · {unit.ccf_acronym}')
            if column == 0:
                ax.legend(frameon=False, fontsize=8)
        upper = max(axes[0, column].get_ylim()[1], axes[1, column].get_ylim()[1])
        axes[0, column].set_ylim(0, upper)
        axes[1, column].set_ylim(0, upper)
    fig.savefig(output / 'cue_vs_choice_alignment.png', dpi=190)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(output / 'aligned_example_curves.csv', index=False)
