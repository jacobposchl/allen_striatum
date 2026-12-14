"""Fixed family PCA coordinates for rolling observed onset/offset responses."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording

FAMILIES = ['left_reward', 'right_reward', 'left_omission', 'right_omission']


def correlation(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.ptp(x[keep]) < 1e-12 or np.ptp(y[keep]) < 1e-12:
        return np.nan
    return float(spearmanr(x[keep], y[keep]).statistic)


def load_trial_responses(cfg):
    """Recover the validated trial responses shared by rolling and block analyses."""
    pca_cfg = OmegaConf.load(resolve(cfg.pca_config))
    response_cfg = OmegaConf.load(resolve(pca_cfg.response_config))
    change_cfg = OmegaConf.load(resolve(cfg.change_config))
    base, old, output = map(resolve, [pca_cfg.output, change_cfg.output, cfg.output])
    points = pd.read_csv(base / 'response_metadata.csv')
    units = pd.read_csv(resolve(response_cfg.source) / 'units.csv').set_index('id')
    previous_order = pd.read_csv(old / 'panel_row_order.csv')
    ordered_ids = previous_order.loc[previous_order.condition.eq(FAMILIES[0])].sort_values('row_rank').unit_id
    ordered_ids = ordered_ids[ordered_ids.isin(points.unit_id)].to_numpy()
    assert len(ordered_ids) == points.unit_id.nunique()
    for family in FAMILIES:
        ids = previous_order.loc[previous_order.condition.eq(family)].sort_values('row_rank').unit_id
        np.testing.assert_array_equal(ids[ids.isin(ordered_ids)], ordered_ids)
    with np.load(base / 'cache/onset_offset_response_vectors.npz') as cached:
        vectors = cached['normalized']
        onset_times = cached['onset_times_s']
        np.testing.assert_array_equal(cached['unit_id'], points.unit_id)
        np.testing.assert_array_equal(cached['condition'], points.condition)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    events = pd.read_csv(resolve(pca_cfg.duration_events))
    trials = events.groupby('trial_index').agg(onset_s=('onset_s', 'min'), condition=('condition', 'first'),
                                             bouts=('event_index', 'size'), duration_s=('duration_s', 'mean'))
    trials = trials.sort_values('onset_s').reset_index()
    trials['condition_trial'] = trials.groupby('condition').cumcount()+1
    original_trials = pd.read_csv(old / 'trials.csv')
    pd.testing.assert_frame_equal(trials[original_trials.columns], original_trials, check_exact=False)
    lookup = pd.Index(trials.trial_index).get_indexer(events.trial_index)
    assert (lookup >= 0).all()
    np.testing.assert_array_equal(np.bincount(lookup), trials.bouts)
    edges = [np.linspace(start, stop, round((stop-start)/pca_cfg.bin_size_s)+1)
             for start, stop in [pca_cfg.onset_window_s, pca_cfg.offset_window_s]]
    baseline_window = np.array([response_cfg.baseline_start_s, response_cfg.baseline_stop_s])
    responses = np.empty((len(trials), len(ordered_ids), sum(len(e)-1 for e in edges)))
    baselines = np.empty(responses.shape[:2])
    mean_rates = np.empty_like(baselines)
    with Recording(response_cfg.recording) as recording:
        origin = float(recording.info['origin_s'])
        current = recording.units.set_index('id').loc[ordered_ids]
        assert np.isfinite(current.drift_ptp).all()
        assert set(units.loc[ordered_ids].ccf_acronym) <= {'CP', 'ACB'}
        begin = np.minimum(events.onset_s + baseline_window[0], events.offset_s + edges[1][0])
        end = np.maximum(events.onset_s + edges[0][-1], events.offset_s + edges[1][-1])
        covered = np.logical_or.reduce([(begin >= a) & (end <= b)
                                       for a, b in recording.intervals('behavior')-origin])
        invalid_trials = np.unique(lookup[~covered])
        print(f'{len(invalid_trials)} trials lack a complete onset/offset window; affected rolling scores will be blank.', flush=True)
        for u, uid in enumerate(ordered_ids):
            source_row = int(units.loc[uid, 'source_unit_row'])
            assert int(recording.units.iloc[source_row].id) == uid
            spikes = recording.spikes(source_row)-origin
            assert np.all(np.diff(spikes) >= 0)
            baseline = np.diff(np.searchsorted(spikes, events.onset_s.to_numpy()[:, None]+baseline_window,
                                               side='left'), axis=1)[:, 0]/np.diff(baseline_window)[0]
            baseline_trial = np.bincount(lookup, weights=baseline)/trials.bouts.to_numpy()
            baselines[:, u] = baseline_trial
            blocks = []
            for alignment, anchor in enumerate(['onset_s', 'offset_s']):
                counts = np.diff(np.searchsorted(spikes, events[anchor].to_numpy()[:, None]+edges[alignment],
                                                side='left'), axis=1)
                rate = counts/np.diff(edges[alignment])
                averaged = np.zeros((len(trials), rate.shape[1]))
                np.add.at(averaged, lookup, rate)
                averaged /= trials.bouts.to_numpy()[:, None]
                if alignment == 0:
                    mean_rates[:, u] = averaged[:, onset_times >= 0].mean(axis=1)
                blocks.append((averaged-baseline_trial[:, None])/np.sqrt(rate.shape[1]))
            responses[:, u] = np.concatenate(blocks, axis=1)
    responses[invalid_trials] = np.nan
    # Independently validate the baseline against the original 100-ms heatmap cache.
    with np.load(old / 'cache/response_change.npz') as cached:
        indices = pd.Index(cached['unit_ids']).get_indexer(ordered_ids)
        np.testing.assert_allclose(baselines, cached['baseline_hz'][:, indices], atol=1e-8)
    return pca_cfg, points, ordered_ids, vectors, trials, responses, baselines, mean_rates


def run(cfg):
    pca_cfg, points, ordered_ids, vectors, trials, responses, baselines, mean_rates = load_trial_responses(cfg)
    output = resolve(cfg.output)
    rolling = int(cfg.rolling_trials)
    assert rolling > 0 and rolling % 2 == 1
    half = rolling//2
    panels, score_tables, correlations, summaries = [], [], [], []
    with threadpool_limits(limits=int(pca_cfg.cpu_threads)):
        for family in FAMILIES:
            training = points.condition.eq(family).to_numpy()
            model = PCA(svd_solver='full').fit(vectors[training])
            training_scores = model.transform(vectors[training])[:, 0]
            metadata = points.loc[training]
            selection = np.flatnonzero(trials.condition.eq(family))
            centers = selection[half:len(selection)-half]
            rolled = np.stack([responses[selection[i-half:i+half+1]].mean(axis=0)
                               for i in range(half, len(selection)-half)])
            magnitude = np.linalg.norm(rolled, axis=-1)
            normalized = np.full_like(rolled, np.nan)
            np.divide(rolled, magnitude[..., None], out=normalized, where=magnitude[..., None] > 1e-12)
            scores = (normalized-model.mean_) @ model.components_[0]
            # Scores are linear projections after normalization, not PCA refits per window.
            finite = np.isfinite(normalized).all(axis=-1)
            np.testing.assert_allclose(scores[finite], model.transform(normalized[finite])[:, 0], atol=1e-12)
            auxiliary = {}
            for name, values in [('baseline_hz', baselines), ('response_rate_hz', mean_rates)]:
                auxiliary[name] = np.stack([values[selection[i-half:i+half+1]].mean(axis=0)
                                           for i in range(half, len(selection)-half)])
            auxiliary['response_magnitude_hz'] = magnitude
            duration = np.array([trials.duration_s.iloc[selection[i-half:i+half+1]].mean()
                                 for i in range(half, len(selection)-half)])
            for u, uid in enumerate(ordered_ids):
                table = trials.iloc[centers][['trial_index', 'condition_trial', 'onset_s']].copy()
                table['condition'], table['unit_id'], table['pc1_score'] = family, uid, scores[:, u]
                table['bout_duration_s'] = duration
                for name, values in auxiliary.items():
                    table[name] = values[:, u]
                score_tables.append(table)
                for name in list(auxiliary)+['recording_time_s', 'bout_duration_s']:
                    values = (trials.onset_s.to_numpy()[centers] if name == 'recording_time_s' else
                              duration if name == 'bout_duration_s' else auxiliary[name][:, u])
                    correlations.append(dict(condition=family, unit_id=uid, variable=name,
                                             spearman_r=correlation(scores[:, u], np.asarray(values))))
            for name, values in [('baseline_hz', metadata.baseline_hz.to_numpy()),
                                 ('response_magnitude_hz', np.hypot(metadata.onset_rms_hz, metadata.offset_rms_hz))]:
                summaries.append(dict(condition=family, comparison='across_neuron_averages', variable=name,
                                      spearman_r=correlation(training_scores, np.asarray(values))))
            panels.append((family, scores.T, len(selection)-half, model.explained_variance_ratio_[0], training.sum()))
            print(f'{family}: PCA N={training.sum()}, PC1={model.explained_variance_ratio_[0]:.1%}; '
                  f'{len(centers)} windows, undefined scores={(~finite).sum()}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(score_tables, ignore_index=True).to_csv(output / 'rolling_pc1_scores.csv', index=False)
    correlation_table = pd.DataFrame(correlations)
    correlation_table.to_csv(output / 'within_neuron_correlations.csv', index=False)
    summary = correlation_table.groupby(['condition', 'variable']).spearman_r.agg(['median', 'count']).reset_index()
    absolute = correlation_table.assign(absolute_r=correlation_table.spearman_r.abs()).groupby(
        ['condition', 'variable']).absolute_r.median().rename('median_absolute_r').reset_index()
    summary = summary.merge(absolute, on=['condition', 'variable'], validate='one_to_one')
    summary.to_csv(output / 'within_neuron_correlation_summary.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'across_neuron_rate_correlations.csv', index=False)
    pd.DataFrame(dict(row_rank=np.arange(1, len(ordered_ids)+1), unit_id=ordered_ids)).to_csv(output / 'row_order.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(summary.to_string(index=False), flush=True)
    plot(cfg, panels, output)


def plot(cfg, panels, output):
    limit = np.nanpercentile(np.abs(np.concatenate([p[1].ravel() for p in panels])), cfg.color_percentile)
    assert np.isfinite(limit) and limit > 0
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#777777')
    for ax, (family, scores, stop, variance, count) in zip(axes.ravel(), panels):
        im = ax.imshow(scores, aspect='auto', interpolation='nearest', cmap=cmap, vmin=-limit, vmax=limit,
                       extent=[cfg.rolling_trials//2+.5, stop+.5, len(scores)+.5, .5])
        ax.set(title=f'{family.replace("_", " · ").upper()} · PC1 {variance:.1%}',
               yticks=[], xticks=np.r_[cfg.rolling_trials//2+1, np.arange(25, stop+1, 25)])
    fig.subplots_adjust(left=.07, right=.86, bottom=.13, top=.80, hspace=.22, wspace=.13)
    fig.suptitle('Lick-relative response position along PC1', fontsize=24, y=.97)
    fig.text(.465, .915, 'Fixed PCA per trial family · 5-trial rolling responses · 105 neurons', ha='center', fontsize=14)
    fig.text(.465, .875, 'Concatenated onset + offset · Baseline-subtracted · Unit-length normalized · 20-ms bins', ha='center', fontsize=12)
    fig.supylabel('Neurons', x=.018, y=.475, fontsize=21)
    fig.supxlabel('Same-type trials – chronological', x=.465, y=.055, fontsize=19)
    bar = fig.colorbar(im, cax=fig.add_axes([.9, .25, .018, .48]), extend='both')
    bar.set_label('PC1 score', fontsize=16, labelpad=12)
    fig.text(.465, .015, 'Same neuron order across panels. Family-specific axes; signs are arbitrary. Color extremes clipped at the 99th percentile.\n'
             'Gray: zero-length response vectors, for which a normalized shape score is undefined.',
             ha='center', fontsize=10)
    path = output / 'condition_pc1_trajectories.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
