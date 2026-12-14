"""Compare CP action/outcome units on identical trials within each session."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.recording import Recording


def heatmaps(panels, path, title, individual=False):
    values = np.concatenate([panel['rates'].ravel() for panel in panels])
    maximum = max(10, 10 * np.ceil(np.quantile(values, .99) / 10))
    positive = values[values > 0]
    if not len(positive):
        raise ValueError('No positive rates to display on a logarithmic scale')
    minimum = positive.min()
    maximum = max(maximum, minimum * 2)
    norm = LogNorm(vmin=minimum, vmax=maximum)
    cmap = ListedColormap(plt.get_cmap('magma')(np.linspace(.15, 1, 256)))
    cmap.set_bad('black')
    fig = plt.figure(figsize=(18, 11))
    outer = fig.add_gridspec(len(panels) // 2, 2, left=.04, right=.9,
                            bottom=.07, top=.84, hspace=.7, wspace=.22)
    for index, panel in enumerate(panels):
        parent = outer[index // 2, index % 2]
        box = parent.get_position(fig)
        fig.text((box.x0 + box.x1) / 2, box.y1 + .046, panel['title'],
                 ha='center', va='bottom', fontsize=12, weight='bold')
        subpanels = parent.subgridspec(1, 2, wspace=.16)
        action = index % 2 == 0
        split_field = 'animal_response' if action else 'rewarded'
        strip_field = 'rewarded' if action else 'animal_response'
        strip_colors = ['#d79a46', '#27896b'] if action else ['#4b9dc0', '#a66bb7']
        conditions = [(0, 'Left choice'), (1, 'Right choice')] if action else [(1, 'Reward'), (0, 'Omission')]
        split_values = panel['trials'][split_field].to_numpy()
        assert np.isin(split_values, [0, 1]).all()
        assert len(split_values) == len(panel['rates'])
        for column, (value, name) in enumerate(conditions):
            inner = subpanels[0, column].subgridspec(1, 2, width_ratios=[.035, 1], wspace=.02)
            strip, ax = [fig.add_subplot(inner[0, column]) for column in range(2)]
            keep = split_values == value
            trials = panel['trials'].loc[keep]
            n = len(trials)
            strip.set(xticks=[], yticks=[])
            for spine in strip.spines.values():
                spine.set_visible(False)
            if n:
                strip.imshow(trials[strip_field].to_numpy()[:, None], aspect='auto',
                             interpolation='nearest', cmap=ListedColormap(strip_colors),
                             vmin=0, vmax=1)
                im = ax.imshow(np.ma.masked_less_equal(panel['rates'][keep], 0),
                               extent=(-.5, 1., n + .5, .5), aspect='auto',
                               interpolation='nearest', cmap=cmap, norm=norm)
            else:
                ax.text(.5, .5, 'No trials', ha='center', va='center', transform=ax.transAxes)
            ax.axvline(0, color='white', ls='--', lw=.8, alpha=.8)
            ax.set(title=f'{name} (n={n})', xlabel='Time from outcome (s)',
                   xticks=[-.5, 0, .5, 1.])
            ax.tick_params(axis='y', labelsize=8)
            if column == 0:
                ax.set_ylabel('Trials (chronological)', labelpad=20)
    handles = [Patch(color=color, label=label) for color, label in
               [('#d79a46', 'Omission'), ('#27896b', 'Reward'),
                ('#4b9dc0', 'Left choice'), ('#a66bb7', 'Right choice'), ('black', '0 Hz')]]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.47, .94),
               ncol=5, frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=16, x=.47, y=.985)
    ticks = sorted(set([minimum, maximum] + [x for x in [1, 2, 5, 10, 20, 40, 80, 160]
                                            if minimum < x < maximum]))
    colorbar = fig.colorbar(im, cax=fig.add_axes([.94, .24, .012, .5]),
                           label='Firing rate (Hz, log scale)' if individual else
                           'Mean firing rate across units (Hz, log scale)', ticks=ticks,
                           format=FuncFormatter(lambda value, _: f'{value:.3g}'),
                           extend='max' if values.max() > maximum else 'neither')
    colorbar.ax.yaxis.set_minor_locator(NullLocator())
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'{path.name}: color limit {maximum:g} Hz; {(values > maximum).mean():.2%} cells saturated')


def run(output):
    cfg = OmegaConf.load(output / 'config.yaml')
    rates = pd.read_csv(output / 'unit_firing_rates.csv')
    tests = pd.read_csv(output / 'neuron_tests.csv')
    # Overlapping units cannot define a contrast between the two groups.
    selected = rates.loc[rates.region.eq('CP') & (rates.pre_action ^ rates.post_outcome)]
    inventory = selected.groupby('session')[['pre_action', 'post_outcome']].sum()
    sessions = inventory.index[(inventory > 0).all(axis=1)]
    if len(sessions) != 3:
        raise ValueError('Expected three sessions with both exclusive CP groups')
    edges = np.linspace(-.5, 1., 16)
    centers = (edges[:-1] + edges[1:]) / 2
    assert np.allclose(np.diff(edges), .1)
    group_panels, session_data, rows = [], {}, []
    for session in sessions:
        folder = output / 'cache' / session
        all_trials = pd.read_csv(folder / 'trials.csv')
        trials = all_trials.loc[all_trials.neural_eligible].copy()
        next_cue = all_trials.goCue_start_time.shift(-1).fillna(np.inf)
        trials = trials.loc[(trials.outcome_time + 1.).le(next_cue.loc[trials.index])]
        trials = trials.reset_index(drop=True)
        units = selected.loc[selected.session.eq(session)].copy().reset_index(drop=True)
        unit_metadata = pd.read_csv(folder / 'units.csv').set_index('global_unit_id')
        with Recording(str(cfg.recording_root) + '/' + session + '.h5') as recording:
            origin = float(recording.info['origin_s'])
            bounds = recording.intervals('behavior') - origin
            covered = np.zeros(len(trials), bool)
            for start, stop in bounds:
                covered |= (trials.outcome_time - .5 >= start) & (trials.outcome_time + 1. <= stop)
            trials = trials.loc[covered].reset_index(drop=True)
            spikes_per_trial = []
            for unit in units.itertuples():
                metadata = unit_metadata.loc[unit.global_unit_id]
                spikes = recording.spikes(int(metadata.source_unit_row)) - origin
                boundaries = trials.outcome_time.to_numpy()[:, None] + edges
                counts = np.diff(np.searchsorted(spikes, boundaries, side='left'), axis=1)
                expected = (np.searchsorted(spikes, boundaries[:, -1], side='left') -
                            np.searchsorted(spikes, boundaries[:, 0], side='left'))
                np.testing.assert_array_equal(counts.sum(axis=1), expected)
                spikes_per_trial.append(counts / .1)
        activity = np.stack(spikes_per_trial, axis=1)
        session_data[session] = (units, trials, activity)
        for group, name in [('pre_action', 'Action'), ('post_outcome', 'Outcome')]:
            mask = units[group].to_numpy(bool)
            mean = activity[:, mask].mean(axis=1)
            title = f'{session[:6]} · {session[7:17]} · {name} (n={mask.sum()})'
            group_panels.append(dict(rates=mean, trials=trials, title=title))
            for i, trial in enumerate(trials.itertuples()):
                rows.extend(dict(session=session, group=group, units=int(mask.sum()),
                                 stored_trial_index=trial.stored_trial_index,
                                 choice=trial.animal_response, rewarded=trial.rewarded,
                                 time_s=float(time), mean_rate_hz=float(value))
                            for time, value in zip(centers, mean[i]))
    heatmaps(group_panels, output / 'action_outcome_trial_group_heatmaps.png',
             'CP trial activity · action (left), outcome (right) · 100 ms bins')
    pd.DataFrame(rows).to_csv(output / 'action_outcome_trial_group_rates.csv', index=False)

    # The session with most outcome positives supplies same-trial examples.
    session = inventory.loc[sessions].post_outcome.idxmax()
    units, trials, activity = session_data[session]
    panels, examples = [], []
    for sorting in ['sua', 'sua', 'mua']:
        for group, name in [('pre_action', 'Action'), ('post_outcome', 'Outcome')]:
            eligible = units.loc[units[group] & units.sorting.eq(sorting) &
                                 ~units.global_unit_id.isin([row['global_unit_id'] for row in examples])]
            ranking = tests.loc[tests.test.eq(group) & tests.global_unit_id.isin(eligible.global_unit_id)]
            unit_id = ranking.sort_values('cv_gain', ascending=False).iloc[0].global_unit_id
            index = np.flatnonzero(units.global_unit_id.eq(unit_id))[0]
            unit = units.iloc[index]
            metadata = pd.read_csv(output / 'cache' / session / 'units.csv').set_index('global_unit_id').loc[unit_id]
            title = f'{name} · unit {int(metadata.id)} · CP · {unit.label} · {sorting.upper()}'
            panels.append(dict(rates=activity[:, index], trials=trials, title=title))
            examples.append(dict(global_unit_id=unit_id, group=group, sorting=sorting,
                                 label=unit.label, session=session, trials=len(trials)))
    heatmaps(panels, output / 'action_outcome_trial_unit_heatmaps.png',
             f'{session[:6]} · {session[7:17]} · individual units · 100 ms bins', individual=True)
    pd.DataFrame(examples).to_csv(output / 'action_outcome_heatmap_examples.csv', index=False)
    print(pd.DataFrame(examples).to_string(index=False))
