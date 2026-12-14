"""Joint onset/offset response geometry for each neuron and trial family."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.bout_duration_alignment import trial_averages, FAMILIES
from src.experiments.tuning.bout_response_maps import load_responses
from src.experiments.tuning.bout_response_similarity import plot_group


def plot_pooled_overview(cfg):
    """Embed all neuron-family vectors together; PCA uses the full neural vectors."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from umap import UMAP

    output = resolve(cfg.output)
    metadata = pd.read_csv(output / 'response_metadata.csv')
    with np.load(output / 'cache/onset_offset_response_vectors.npz') as cached:
        vectors = cached['normalized']
        np.testing.assert_array_equal(cached['unit_id'], metadata.unit_id)
        np.testing.assert_array_equal(cached['condition'], metadata.condition)
    assert not metadata.duplicated(['unit_id', 'condition']).any()
    assert set(metadata.condition) == set(FAMILIES)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        coordinates = UMAP(n_components=2, n_neighbors=int(cfg.n_neighbors),
                           min_dist=float(cfg.min_dist), metric='euclidean',
                           random_state=int(cfg.seed), n_jobs=1).fit_transform(vectors)
        outcome_variance = {}
        for outcome in ['reward', 'omission']:
            selected = metadata.condition.isin([f'left_{outcome}', f'right_{outcome}']).to_numpy()
            pca = PCA(svd_solver='full').fit(vectors[selected])
            variance = pca.explained_variance_ratio_
            cumulative = np.cumsum(variance)
            np.testing.assert_allclose(cumulative[-1], 1, atol=1e-12)
            assert np.all(np.diff(cumulative) >= 0)
            outcome_variance[outcome] = (variance, cumulative, selected.sum())
    assert np.isfinite(coordinates).all()
    metadata.assign(umap_1=coordinates[:, 0], umap_2=coordinates[:, 1]).to_csv(
        output / 'pooled_umap_coordinates.csv', index=False)
    pd.concat([pd.DataFrame(dict(outcome=outcome, component=np.arange(1, len(variance)+1),
                                explained_variance_ratio=variance,
                                cumulative_variance_explained=cumulative, n_responses=count))
               for outcome, (variance, cumulative, count) in outcome_variance.items()]).to_csv(
        output / 'outcome_pca_explained_variance.csv', index=False)
    fig = plt.figure(figsize=(17, 10))
    grid = fig.add_gridspec(2, 1, left=.065, right=.98,
                           top=.85, bottom=.09, hspace=.34)
    top_grid = grid[0].subgridspec(1, 3, wspace=.22)
    bottom_grid = grid[1].subgridspec(1, 2, wspace=.25)
    palettes = [
        ('region', 'Anatomical region', [('CP', 'CP', '#c99419'), ('ACB', 'ACB', '#334b62')]),
        ('cell_type', 'Cell type', [('Unlabeled', 'Untagged', '#bdbdbd'),
                                  ('D1', 'D1', '#7b3294'), ('D2', 'D2', '#008837')]),
        ('condition', 'Choice × outcome', [('left_reward', 'Left reward', '#db4c97'),
                                           ('right_reward', 'Right reward', '#7e57c2'),
                                           ('left_omission', 'Left omission', '#f28e1c'),
                                           ('right_omission', 'Right omission', '#109e83')]),
    ]
    for col, (column, title, categories) in enumerate(palettes):
        ax = fig.add_subplot(top_grid[0, col])
        for value, label, color in categories:
            selected = metadata[column].eq(value).to_numpy()
            ax.scatter(*coordinates[selected].T, c=color, label=label,
                       s=23, alpha=.8, edgecolors='none')
        for dim, set_limits in [(0, ax.set_xlim), (1, ax.set_ylim)]:
            lo, hi = coordinates[:, dim].min(), coordinates[:, dim].max()
            pad = .06 * (hi-lo)
            set_limits(lo-pad, hi+pad)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.legend(loc='best', framealpha=.9, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    for col, (outcome, (_, cumulative, count)) in enumerate(outcome_variance.items()):
        ax = fig.add_subplot(bottom_grid[0, col])
        components = np.arange(1, 9)
        ax.bar(components, cumulative[:8], color='#365d81', width=.7)
        ax.set(xlim=(.4, 8.6), ylim=(0, 1.02), xlabel='Number of PCs', xticks=components,
               ylabel='Cumulative variance explained', title=f'{outcome.title()} PCA · Left + right')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
        print(f'{outcome}: {count} responses; PC1–8: {cumulative[7]:.1%}', flush=True)
    fig.suptitle('December 10 · All trial families', fontsize=23, y=.98)
    fig.text(.5, .94, f'Concatenated onset + offset responses · {len(metadata)} points · '
             f'{metadata.unit_id.nunique()} neurons\nOne point = one neuron in one trial family',
             ha='center', va='top', fontsize=12, linespacing=1.5)
    path = output / 'pooled_umap_pca_variance.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)


def run(cfg):
    points, original_onset, _ = load_responses(cfg)
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    source, output = resolve(response_cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units = pd.read_csv(source / 'units.csv').set_index('id')
    pairs = pd.read_csv(source / 'psth_selected_unit_bouts.csv')
    original_events = pd.read_csv(source / 'psth_bout_events.csv').set_index('event_index')
    events = pd.read_csv(resolve(cfg.duration_events)).set_index('event_index')
    pd.testing.assert_frame_equal(events[original_events.columns], original_events)
    gap = float(OmegaConf.load(source / 'config.yaml').bout_gap_s)
    dt = float(cfg.bin_size_s)
    edges = []
    for start, stop in [cfg.onset_window_s, cfg.offset_window_s]:
        count = round((stop - start) / dt)
        if count < 1 or not np.isclose(count * dt, stop - start):
            raise ValueError('Each response window must contain a positive integer number of bins')
        edges.append(np.linspace(start, stop, count + 1))
    if not np.allclose(cfg.onset_window_s, [-response_cfg.before_s, response_cfg.after_s]) or not np.isclose(dt, response_cfg.bin_size_s):
        raise ValueError('Onset bins must match the preceding analysis for direct validation')
    baseline_window = np.array([response_cfg.baseline_start_s, response_cfg.baseline_stop_s], dtype=float)
    if not baseline_window[0] < baseline_window[1] <= 0:
        raise ValueError('Invalid pre-onset baseline window')
    curves = [np.empty((len(points), len(e) - 1)) for e in edges]
    support = []
    pair_lookup = {(int(uid), condition): part for (uid, condition), part in pairs.groupby(['unit_id', 'condition'])}
    with Recording(response_cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        bounds = recording.intervals('behavior') - origin
        contacts = np.sort(np.r_[recording.events('left_lick'), recording.events('right_lick')]) - origin
        starts = np.flatnonzero(np.r_[True, np.diff(contacts) > gap])
        stops = np.r_[starts[1:] - 1, len(contacts) - 1]
        onset = contacts[starts]
        index = np.clip(np.searchsorted(onset, events.onset_s), 0, len(onset) - 1)
        previous = np.maximum(index - 1, 0)
        index = np.where(abs(onset[previous] - events.onset_s.to_numpy()) <
                         abs(onset[index] - events.onset_s.to_numpy()), previous, index)
        np.testing.assert_allclose(onset[index], events.onset_s, atol=1e-8, rtol=0)
        np.testing.assert_allclose(contacts[stops[index]], events.offset_s, atol=1e-8, rtol=0)
        spikes_by_unit = {int(uid): recording.spikes(int(units.loc[uid, 'source_unit_row'])) - origin
                          for uid in points.unit_id.unique()}
        for row_index, row in points.iterrows():
            selected = pair_lookup[(int(row.unit_id), row.condition)]
            bout = events.loc[selected.event_index]
            np.testing.assert_array_equal(bout.trial_index, selected.trial_index)
            np.testing.assert_array_equal(bout.condition, selected.condition)
            start = np.minimum(bout.onset_s + min(edges[0][0], baseline_window[0], -gap),
                               bout.offset_s + edges[1][0])
            stop = np.maximum(bout.onset_s + edges[0][-1], bout.offset_s + max(edges[1][-1], gap))
            covered = np.logical_or.reduce([(start >= a) & (stop <= b) for a, b in bounds])
            if not covered.all():
                raise ValueError(f'Incomplete paired windows for unit {row.unit_id} / {row.condition}; '
                                 'cannot preserve the preceding selection')
            spikes = spikes_by_unit[int(row.unit_id)]
            baseline_counts = np.diff(np.searchsorted(spikes, bout.onset_s.to_numpy()[:, None] + baseline_window,
                                                     side='left'), axis=1)
            baseline_hz = baseline_counts / np.diff(baseline_window)[0]
            baseline_mean = trial_averages(baseline_hz, bout.trial_index).mean()
            np.testing.assert_allclose(baseline_mean, row.baseline_hz, atol=1e-9)
            for alignment, anchor in enumerate(['onset_s', 'offset_s']):
                counts = np.diff(np.searchsorted(spikes, bout[anchor].to_numpy()[:, None] + edges[alignment],
                                                 side='left'), axis=1)
                delta_hz = counts / np.diff(edges[alignment]) - baseline_hz
                curves[alignment][row_index] = trial_averages(delta_hz, bout.trial_index).mean(axis=0)
            support.append(dict(unit_id=int(row.unit_id), condition=row.condition,
                                trials=bout.trial_index.nunique(), bouts=len(bout)))
    # The onset half must reproduce the exact raw curves used in the old figures.
    np.testing.assert_allclose(curves[0], original_onset, atol=1e-9)
    weighted = np.concatenate([curve / np.sqrt(curve.shape[1]) for curve in curves], axis=1)
    norms = np.linalg.norm(weighted, axis=1)
    if not np.isfinite(weighted).all() or np.any(norms <= 1e-12):
        raise ValueError('Joint response vectors must be finite and nonzero')
    normalized = weighted / norms[:, None]
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(norms ** 2, sum(np.mean(curve ** 2, axis=1) for curve in curves))
    metadata = points.drop(columns='magnitude_hz').copy()
    metadata['onset_rms_hz'] = np.sqrt(np.mean(curves[0] ** 2, axis=1))
    metadata['offset_rms_hz'] = np.sqrt(np.mean(curves[1] ** 2, axis=1))
    metadata['offset_energy_fraction'] = metadata.offset_rms_hz ** 2 / norms ** 2
    metadata = metadata.merge(pd.DataFrame(support), on=['unit_id', 'condition'], how='left', validate='one_to_one')
    pd.testing.assert_frame_equal(metadata[['unit_id', 'condition']], points[['unit_id', 'condition']])
    metadata.to_csv(output / 'response_metadata.csv', index=False)
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / 'onset_offset_response_vectors.npz',
                        unit_id=metadata.unit_id.to_numpy(), condition=metadata.condition.to_numpy(dtype=str),
                        onset_delta_hz=curves[0], offset_delta_hz=curves[1], normalized=normalized,
                        onset_times_s=(edges[0][:-1] + edges[0][1:]) / 2,
                        offset_times_s=(edges[1][:-1] + edges[1][1:]) / 2)
    for family in FAMILIES:
        selected = metadata.condition.eq(family).to_numpy()
        plot_group(cfg, metadata.loc[selected].reset_index(drop=True), normalized[selected],
                   output / 'by_condition' / family, family.replace('_', ' · ').title(),
                   response_label='Normalized onset + offset responses')
    print(f'Validated {len(points)} responses across {points.unit_id.nunique()} neurons; '
          f'{curves[0].shape[1]} onset + {curves[1].shape[1]} offset bins. '
          'Original onset curves reproduced; no bouts or neurons dropped.', flush=True)
