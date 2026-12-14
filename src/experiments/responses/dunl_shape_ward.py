"""Exact Ward clustering of a time-stratified, neuron-balanced trial sample."""
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import dendrogram, is_valid_linkage, linkage

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def sample_trials(table, count, rng):
    """Choose one eligible trial from each equal-count chronological stratum."""
    sampled = []
    for unit_index, group in table.groupby('unit_index', sort=True):
        if len(group) < count:
            raise ValueError(f'Unit {unit_index} has fewer than {count} eligible trials')
        ordered = group.sort_values(['goCue_start_time', 'source_trial_row'])
        for stratum, rows in enumerate(np.array_split(ordered.index.to_numpy(), count)):
            selected = table.loc[[rng.choice(rows)]].copy()
            selected['time_stratum'] = stratum
            sampled.append(selected)
    return pd.concat(sampled, ignore_index=True)


def draw(features, sampled, tree, cfg, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.labelcolor': '#33393d', 'text.color': '#33393d',
                         'axes.edgecolor': '#b5b9bb', 'axes.linewidth': .6})
    fig = plt.figure(figsize=(cfg.figure.width, cfg.figure.height))
    left, bottom, width = .105, .08, .745
    height = width * cfg.figure.width / cfg.figure.height
    ax = fig.add_axes([left, bottom, width, height])
    family_ax = fig.add_axes([left, bottom + height + .005, width, .014])
    tree_ax = fig.add_axes([left, bottom + height + .03, width, .14])
    color_ax = fig.add_axes([.885, bottom + height * .24, .019, height * .52])

    hierarchy = dendrogram(tree, ax=tree_ax, no_labels=True,
                           distance_sort='ascending', color_threshold=0,
                           above_threshold_color='#53616a')
    for collection in tree_ax.collections:
        collection.set_linewidth(.45)
    tree_ax.set_ylabel('Ward distance', fontsize=11)
    tree_ax.yaxis.set_major_locator(MaxNLocator(3))
    tree_ax.tick_params(axis='y', labelsize=10, width=.6, length=3)
    tree_ax.set_xticks([])
    for spine in ['top', 'right', 'bottom']:
        tree_ax.spines[spine].set_visible(False)

    order = np.asarray(hierarchy['leaves'])
    np.testing.assert_array_equal(np.sort(order), np.arange(len(sampled)))
    sorted_features = features[order].astype(np.float32)
    similarity = sorted_features @ sorted_features.T
    np.testing.assert_allclose(np.diag(similarity), 1., atol=1e-5)
    np.testing.assert_allclose(similarity[:128, :128], similarity[:128, :128].T,
                               atol=1e-6)
    check = np.corrcoef(features[order[:32]])
    np.testing.assert_allclose(similarity[:32, :32], check, atol=1e-5)
    np.clip(similarity, -1., 1., out=similarity)
    n = len(sampled)
    image = ax.imshow(similarity, cmap='RdBu_r', vmin=-1, vmax=1,
                      origin='upper', extent=[0, n, n, 0],
                      interpolation='antialiased', interpolation_stage='data')
    ax.set(xlabel='Trial shapes (Ward order)', ylabel='Trial shapes (Ward order)')
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(MaxNLocator(4, integer=True))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.tick_params(length=3, width=.6, labelsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colors = ['#765a9e', '#3b8d80']
    family_ax.imshow(sampled['shape'].to_numpy()[order][None, :],
                     cmap=ListedColormap(colors), vmin=.5, vmax=2.5,
                     extent=[0, n, 0, 1], aspect='auto', interpolation='nearest')
    family_ax.set_axis_off()
    bar = fig.colorbar(image, cax=color_ax, ticks=[-1, -.5, 0, .5, 1])
    bar.set_label('Shape similarity (Pearson r)', labelpad=10)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=3, width=.6, labelsize=11)
    handles = [Patch(facecolor=color, label=label) for color, label in zip(
        colors, ['Dip / recovery', 'Rise / decay'])]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .985),
               ncol=2, frameon=False, handlelength=1.2, columnspacing=1.7)
    fig.savefig(output/'ward_trial_shape_similarity.png', dpi=cfg.figure.dpi,
                facecolor='white')
    plt.close(fig)
    return order


def run(cfg):
    require_compute()
    started = time.monotonic()
    if not isinstance(cfg.trials_per_unit, int) or cfg.trials_per_unit < 2:
        raise ValueError('trials_per_unit must be an integer of at least two')
    source, cache, output = map(resolve, [cfg.source, cfg.cache, cfg.output])
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing outputs: {output}')
    saved = OmegaConf.load(source/'config.yaml')
    filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(filters):
        raise ValueError('Cached analysis uses different eligibility filters')
    units = pd.read_csv(cache/'units.csv')
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Cached units no longer satisfy the shared filters')
    all_trials = pd.read_csv(source/'trial_shapes.csv')
    all_trials['cache_row'] = np.arange(len(all_trials))
    eligible = all_trials[all_trials['shape'] > 0].copy()
    sampled = sample_trials(eligible, cfg.trials_per_unit, np.random.default_rng(cfg.seed))
    sampled['sample_index'] = np.arange(len(sampled))
    if sampled.cache_row.duplicated().any():
        raise ValueError('The sample contains repeated trial rows')
    if set(sampled.unit_index) != set(eligible.unit_index):
        raise ValueError('The sample does not cover every eligible neuron')
    if not (sampled.groupby('unit_index').size() == cfg.trials_per_unit).all():
        raise ValueError('The sample is not balanced across neurons')
    with np.load(cache/'reconstructions.npz') as data:
        if str(data['fingerprint']) != saved.resolved.source_fingerprint:
            raise ValueError('Reconstructions do not match the saved shape labels')
        rates = data['rates']
        if len(rates) != len(all_trials):
            raise ValueError('Reconstruction rows do not match the trial table')
        features = rates[sampled.cache_row.to_numpy()].astype(np.float64)
        times = data['times']
    features -= features.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norm < 1e-7):
        raise ValueError('Selected curves include nonfinite or unresolved shapes')
    features /= norm[:, None]
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1., atol=1e-10)
    sampled = sampled.merge(units[['unit_index', 'global_unit_id', 'animal',
                                    'recording_file', 'label', 'ccf_acronym']],
                              on='unit_index', how='left', validate='many_to_one')
    if sampled.animal.isna().any():
        raise ValueError('Missing metadata for selected curves')

    print(f'Clustering {len(sampled):,} trial shapes from '
          f'{sampled.unit_index.nunique()} units using exact Euclidean Ward linkage.', flush=True)
    # Ward requires Euclidean observations; correlation is used only for display.
    tree = linkage(features, method='ward', metric='euclidean', optimal_ordering=False)
    is_valid_linkage(tree, throw=True)
    if np.any(np.diff(tree[:, 2]) < -1e-10):
        raise ValueError('Unexpected reversal of Ward merge distances')
    output.mkdir(parents=True)
    cfg.unit_filters = filters
    cfg.resolved = dict(
        source_fingerprint=saved.resolved.source_fingerprint,
        eligible_neuron_trials=len(eligible), sampled_neuron_trials=len(sampled),
        units=int(sampled.unit_index.nunique()), time_bins=len(times),
        trials_by_split={str(k): int(v) for k, v in sampled.split.value_counts().items()},
        selection=f'One random eligible trial from each of {cfg.trials_per_unit} equal-count chronological strata per neuron',
        features='Frozen 110-bin DUNL curve; subtract temporal mean and divide by L2 norm',
        clustering='Exact Ward linkage on sampled normalized curves with Euclidean distance; no UMAP coordinates or family labels',
        ordering='Same Ward dendrogram leaf order on rows and columns; children sorted by merge distance',
        similarity='Pearson correlation between normalized response curves; fixed color scale -1 to 1',
        family_strip='Existing family assignments shown for reference only; not used for sampling or clustering',
        interpretation='Descriptive balanced sample from all recording periods, including model-fitting trials; no chosen cluster count')
    pd.DataFrame(tree, columns=['left_child', 'right_child', 'ward_distance', 'n_leaves']).to_csv(
        output/'ward_linkage.csv', index=False)
    print('Ward clustering complete; drawing the ordered correlation matrix.', flush=True)
    order = draw(features, sampled, tree, cfg, output)
    ordered = sampled.iloc[order].copy()
    ordered.insert(0, 'ward_order', np.arange(len(ordered)))
    ordered.to_csv(output/'ordered_trials.csv', index=False)
    cfg.resolved.elapsed_seconds = round(time.monotonic() - started, 2)
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Saved {output / "ward_trial_shape_similarity.png"}', flush=True)
