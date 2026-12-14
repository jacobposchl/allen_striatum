"""Raw event counts on the existing December 10 joint UMAP coordinates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, Normalize
import numpy as np
import pandas as pd

from src.data.recording import Recording


def count_events(source, trials, units):
    inventory = pd.read_csv(source.parent / 'recordings.csv').set_index('session').loc['2024-12-10']
    onset, offset = trials.onset_s.to_numpy(), trials.offset_s.to_numpy()
    stop = onset + 3
    if not ((offset >= onset) & (offset < stop)).all():
        raise ValueError('Bout boundaries are outside the intended response window.')
    during = np.empty((len(trials), len(units)), dtype=int)
    after = np.empty_like(during)
    with Recording(inventory.source_path) as recording:
        if recording.identity != inventory.source_identity:
            raise ValueError('Recording differs from the model source.')
        origin = float(recording.info['origin_s'])
        contacts = np.sort(np.concatenate([recording.events(side + '_lick') - origin for side in ['left', 'right']]))
        # CSV round-tripping may shift a boundary by a few floating-point ulps.
        tolerance = 1e-7
        for boundary in [onset, offset]:
            nearest = np.searchsorted(contacts, boundary)
            error = np.minimum(abs(contacts[np.clip(nearest, 0, len(contacts)-1)] - boundary),
                               abs(contacts[np.clip(nearest-1, 0, len(contacts)-1)] - boundary))
            if not (error < tolerance).all():
                raise ValueError('Saved bout boundaries do not match raw lick contacts.')
        licks = np.searchsorted(contacts, offset + tolerance, side='right') - np.searchsorted(contacts, onset - tolerance)
        if (licks < 1).any():
            raise ValueError('A bout must contain at least one lick.')
        # Compare full-window raw spike totals with the original model cache.
        all_units = pd.read_csv(source.parent / 'recordings/2024-12-10/units.csv')
        with np.load(source.parent / 'cache/2024-12-10.npz') as cache:
            totals = cache['counts'].sum(-1)
        columns = pd.Index(all_units.id).get_indexer(units.id)
        for column, unit in enumerate(units.itertuples()):
            spikes = recording.spikes(int(unit.source_unit_row)) - origin
            boundaries = np.searchsorted(spikes, np.stack([onset, offset, stop]))
            during[:, column] = boundaries[1] - boundaries[0]
            after[:, column] = boundaries[2] - boundaries[1]
            full = boundaries[2] - np.searchsorted(spikes, onset - .5)
            np.testing.assert_array_equal(full, totals[:, columns[column]])
    metadata = trials[['stored_trial_index', 'onset_s', 'offset_s', 'bout_duration_s']].copy()
    metadata['licks_during_bout'] = licks
    metadata['post_offset_window_s'] = stop - offset
    counts = pd.DataFrame(dict(stored_trial_index=np.repeat(trials.stored_trial_index, len(units)),
        unit_id=np.tile(units.id, len(trials)), spikes_during_bout=during.ravel(), spikes_after_offset=after.ravel()))
    return counts.merge(metadata, on='stored_trial_index', validate='many_to_one')


def plot(points, output, column, title, description, logarithmic, spike_max):
    maximum = spike_max if logarithmic else int(points[column].max())
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=maximum) if logarithmic else Normalize(0, maximum)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), sharex=True, sharey=True)
    for ax, choice in zip(axes, ['Left', 'Right']):
        selected = points[points.choice.eq(choice)].sample(frac=1, random_state=42)
        artist = ax.scatter(selected.umap_1, selected.umap_2, c=selected[column],
            norm=norm, cmap='viridis', s=1.6, linewidths=0, rasterized=True)
        ax.set_title(f'{choice} choice', fontsize=16)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    for coordinate, setter in [('umap_1', 'set_xlim'), ('umap_2', 'set_ylim')]:
        low, high = points[coordinate].min(), points[coordinate].max()
        padding = .04 * (high-low)
        getattr(axes[0], setter)(low-padding, high+padding)
    fig.subplots_adjust(left=.045, right=.88, bottom=.08, top=.77, wspace=.12)
    color_axis = fig.add_axes([.91, .17, .017, .51])
    bar = fig.colorbar(artist, cax=color_axis)
    if logarithmic:
        ticks = [x for x in [0, 1, 3, 10, 30, 100, 300, 1000] if x <= maximum]
        bar.set_ticks(ticks, labels=[str(x) for x in ticks])
    bar.set_label('Spike count (log spacing)' if logarithmic else 'Lick count')
    fig.suptitle(f'December 10 · CP joint representation\n{title}', fontsize=18, y=.98)
    fig.text(.5, .855, description, ha='center', fontsize=12)
    path = output / f'{column}_umap.png'
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(path.resolve(), flush=True)


def run(source):
    points = pd.read_csv(source / 'joint_coordinates.csv')
    points = points.loc[points.region.eq('CP')].copy()
    trials = pd.read_csv(source.parent / 'recordings/2024-12-10/trials.csv')
    units = pd.read_csv(source.parent / 'recordings/2024-12-10/units.csv')
    units = units.loc[units.ccf_acronym.eq('CP')]
    if len(points) != len(trials) * len(units):
        raise ValueError('Incomplete CP neuron–trial coordinates.')
    metadata = trials.set_index('stored_trial_index')
    np.testing.assert_array_equal(points.condition, points.stored_trial_index.map(metadata.condition))
    counts = count_events(source, trials, units)
    points = points.merge(counts, on=['stored_trial_index', 'unit_id'], validate='one_to_one')
    if len(points) != len(counts) or points.isna()[counts.columns].any().any():
        raise ValueError('Missing counts for UMAP points.')
    output = source / 'cp_bout_counts'
    output.mkdir(exist_ok=True)
    counts.to_csv(output / 'neuron_trial_counts.csv', index=False)
    spike_max = int(points[['spikes_after_offset', 'spikes_during_bout']].to_numpy().max())
    for column, title, description, logarithmic in [
        ('spikes_after_offset', 'Spikes after lick-bout offset', 'Counted from bout offset to +3 s after bout onset', True),
        ('spikes_during_bout', 'Spikes during the lick bout', 'Counted from bout onset to bout offset', True),
        ('licks_during_bout', 'Number of licks during the bout', 'Both spouts · Includes the first and last lick', False),
    ]:
        plot(points, output, column, title, description, logarithmic, spike_max)
    print(counts[['spikes_after_offset', 'spikes_during_bout', 'licks_during_bout']].describe().to_string())
    print(f'{len(points):,} points; all raw spike totals match model cache; unchanged UMAP coordinates.')
