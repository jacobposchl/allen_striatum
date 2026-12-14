"""Unsmoothed 100 ms trial rates for one unit on the analysis trial set."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, SymLogNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording
from src.data.intervals import intersect


def run(output, global_unit_id):
    cfg = OmegaConf.load(output / 'config.yaml')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    match = tests.loc[tests.global_unit_id.eq(global_unit_id) & tests.test.eq('pre_action')]
    if len(match) != 1:
        raise ValueError('Expected one tested unit matching the requested ID')
    record = match.iloc[0]
    folder = output / 'cache' / record.recording
    units = pd.read_csv(folder / 'units.csv').set_index('global_unit_id')
    unit = units.loc[global_unit_id]
    if pd.isna(unit.drift_ptp):
        raise ValueError('Requested unit has no drift measurement')
    trials = pd.read_csv(folder / 'trials.csv')
    trials = trials.loc[trials.neural_eligible].reset_index(drop=True)
    # These edges include the exact original five pre-choice and ten post-outcome
    # bins, with a single additional bin spanning the event.
    edges = np.linspace(-.55, 1.05, 17)
    with Recording(str(cfg.recording_root) + '/' + record.recording + '.h5') as recording:
        spikes = recording.spikes(int(unit.source_unit_row)) - float(recording.info['origin_s'])
        boundaries = trials.pre_anchor_s.to_numpy()[:, None] + edges
        bounds = recording.intervals('behavior') - float(recording.info['origin_s'])
        covered = np.zeros(len(trials), bool)
        for low, high in bounds:
            covered |= (boundaries[:, 0] >= low) & (boundaries[:, -1] <= high)
        if not covered.all():
            raise ValueError('Some requested trial windows exceed behavior coverage')
        counts = np.diff(np.searchsorted(spikes, boundaries, side='left'), axis=1)
        observed = intersect(recording.intervals('behavior'), recording._interval('spikes/domain'))
        observed = observed - float(recording.info['origin_s'])
        session_count = np.diff(np.searchsorted(spikes, observed, side='left'), axis=1).sum()
        session_mean = session_count / np.diff(observed, axis=1).sum()
    with np.load(folder / 'responses.npz') as arrays:
        index = np.flatnonzero(arrays['unit_id'] == unit.id)[0]
        np.testing.assert_array_equal(trials.stored_trial_index, arrays['stored_trial_index'])
        np.testing.assert_array_equal(counts[:, :5], arrays['pre_counts'][:, index])
    rates = counts / .1
    changes = rates - session_mean
    maximum = max(20, 10 * np.ceil(np.quantile(np.abs(changes), .99) / 10))
    norm = SymLogNorm(linthresh=10, vmin=-maximum, vmax=maximum, base=10)
    fig = plt.figure(figsize=(11, 7))
    grid = fig.add_gridspec(1, 2, left=.08, right=.84, bottom=.12, top=.80, wspace=.27)
    for choice, name in [(0, 'Left choice'), (1, 'Right choice')]:
        sub = grid[0, choice].subgridspec(1, 2, width_ratios=[1, .04], wspace=.025)
        ax, strip = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
        ordered = trials.loc[trials.animal_response.eq(choice)].sort_values(
            ['rewarded', 'stored_trial_index'], ascending=[False, True], kind='stable')
        indices = ordered.index.to_numpy()
        n = len(ordered)
        reward_count = int(ordered.rewarded.eq(1).sum())
        assert ordered.rewarded.is_monotonic_decreasing
        im = ax.imshow(changes[indices], aspect='auto',
                       interpolation='nearest', extent=(edges[0], edges[-1], n + .5, .5),
                       cmap='RdBu_r', norm=norm)
        ax.axvline(0, ls='--', color='#444444', lw=1)
        if 0 < reward_count < n:
            ax.axhline(reward_count + .5, color='#222222', lw=1.1)
        ax.set(title=f'{name} (n={n})', xlabel='Time from choice (s)',
               ylabel='Trials (reward → omission)', xticks=[-.5, 0, .5, 1])
        strip.imshow(ordered.rewarded.to_numpy()[:, None], aspect='auto',
                     interpolation='nearest', cmap=ListedColormap(['#d79a46', '#27896b']), vmin=0, vmax=1)
        strip.set(xticks=[], yticks=[])
        for spine in strip.spines.values():
            spine.set_visible(False)
        print(f'{name}: {reward_count} reward trials, {n - reward_count} omissions')
    handles = [Patch(color=color, label=label) for color, label in
               [('#27896b', 'Reward'), ('#d79a46', 'Omission')]]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.47, .89), ncol=2, frameon=False)
    label = 'Untagged' if unit.label == 'Unlabeled' else unit.label
    fig.suptitle(f'{record.session} · unit {int(unit.id)} · {unit.ccf_acronym} · {label} · '
                 f'{unit.decoder_label.upper()}\n100 ms bins', fontsize=14, x=.47, y=.98)
    ticks = sorted(set([-maximum, -10, 0, 10, maximum] +
                       [sign * x for x in [40, 80, 160] for sign in [-1, 1] if x < maximum]))
    cb = fig.colorbar(im, cax=fig.add_axes([.89, .2, .018, .55]), ticks=ticks,
                      format=FuncFormatter(lambda value, _: f'{value:g}'),
                      extend='both' if np.abs(changes).max() > maximum else 'neither',
                      label='FR − session mean FR (Hz, symmetric log scale)')
    cb.ax.yaxis.set_minor_locator(NullLocator())
    prefix = f'{record.recording}_unit_{int(unit.id)}_choice_heatmap'
    fig.savefig(output / f'{prefix}.png', dpi=200)
    plt.close(fig)
    table = trials[['stored_trial_index', 'animal_response', 'rewarded', 'pre_anchor_s']].copy()
    table['session_mean_hz'] = session_mean
    for i, center in enumerate((edges[:-1] + edges[1:]) / 2):
        table[f'rate_hz_at_{center:+.2f}s'] = rates[:, i]
        table[f'change_hz_at_{center:+.2f}s'] = changes[:, i]
    table = table.sort_values(['animal_response', 'rewarded', 'stored_trial_index'],
                              ascending=[True, False, True], kind='stable')
    table['row_within_choice'] = table.groupby('animal_response').cumcount() + 1
    table.to_csv(output / f'{prefix}.csv', index=False)
    print(f'{len(trials)} trials; session mean {session_mean:.6f} Hz; '
          f'color range ±{maximum:g} Hz; {(np.abs(changes) > maximum).mean():.2%} bins saturated.')
    print(output / f'{prefix}.png')
