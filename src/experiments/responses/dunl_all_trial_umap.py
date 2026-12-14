"""Descriptive UMAP of all normalized DUNL neuron-trial response curves."""
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters, unit_filter_mask


def draw(table, cfg, output):
    colors = np.array(['#765a9e', '#3b8d80'])
    labels = ['Dip / recovery', 'Rise / decay']
    coordinates = table[['umap_1', 'umap_2']].to_numpy()
    order = np.random.default_rng(cfg.seed).permutation(len(table))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14,
                         'axes.labelcolor': '#33393d', 'text.color': '#33393d'})
    fig, ax = plt.subplots(figsize=(cfg.figure.width, cfg.figure.height))
    fig.subplots_adjust(left=.055, right=.99, bottom=.085, top=.9)
    ax.scatter(*coordinates[order].T, c=colors[table['shape'].to_numpy()[order]-1],
               s=.32, alpha=.45, linewidths=0, rasterized=True)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(.025)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=7,
                      label=label) for color, label in zip(colors, labels)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .995),
               frameon=False, ncol=2, handletextpad=.35, columnspacing=1.7)
    fig.savefig(output/'all_trial_shape_umap.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    import numba
    import umap

    source, cache, output = map(resolve, [cfg.source, cfg.cache, cfg.output])
    saved = OmegaConf.load(source/'config.yaml')
    filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(filters):
        raise ValueError('Cached shape analysis uses different eligibility filters')
    units = pd.read_csv(cache/'units.csv')
    if not unit_filter_mask(units, filters).all():
        raise ValueError('Cached units no longer satisfy the shared filters')
    all_trials = pd.read_csv(source/'trial_shapes.csv')
    all_trials['cache_row'] = np.arange(len(all_trials))
    table = all_trials[all_trials['shape'] > 0].copy().reset_index(drop=True)
    if set(table['shape'].unique()) != {1, 2}:
        raise ValueError('Expected the existing two-family assignments')
    with np.load(cache/'reconstructions.npz') as cached:
        if str(cached['fingerprint']) != saved.resolved.source_fingerprint:
            raise ValueError('DUNL reconstructions do not match the shape labels')
        rates = cached['rates']
        if len(rates) != len(all_trials):
            raise ValueError('Reconstruction rows do not match the trial table')
        features = rates[table.cache_row.to_numpy()].astype(np.float32, copy=True)
        times = cached['times']
    del rates
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norms < 1e-7):
        raise ValueError('Eligible curves include nonfinite or unresolved shapes')
    features /= norms[:, None]
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1., atol=1e-5)
    table['early_minus_late'] = np.sqrt(len(times)) * (
        features[:, (times >= 0) & (times < 1)].mean(axis=1)
        - features[:, (times >= 2) & (times < 5)].mean(axis=1))
    table = table.merge(units[['unit_index', 'animal', 'recording_file', 'label', 'ccf_acronym']],
                        on='unit_index', how='left', validate='many_to_one')
    if table.animal.isna().any() or len(table) != int((all_trials['shape'] > 0).sum()):
        raise ValueError('Eligible trials were lost during metadata attachment')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing outputs: {output}')
    output.mkdir(parents=True)
    cfg.unit_filters = filters
    cfg.resolved = dict(
        source_fingerprint=saved.resolved.source_fingerprint,
        units=int(table.unit_index.nunique()), neuron_trials=len(table),
        original_neuron_trials=len(all_trials), excluded_unresolved=int((all_trials['shape'] == 0).sum()),
        trials_by_split={str(k): int(v) for k, v in table.split.value_counts().items()},
        features='110-bin frozen DUNL reconstruction; subtract trial temporal mean and divide by L2 norm',
        selection='Every assigned curve across train, validation, test, and purged boundary rows; no subsampling',
        fit='Fresh UMAP on all eligible curves; no projection from the previous sampled map',
        color='Existing frozen response-family assignment; not used to fit UMAP',
        weighting='One point per neuron-trial; units with more eligible trials contribute more points',
        randomization='NumPy seed sets the initial random stream; parallel UMAP optimization is not bitwise deterministic',
        interpretation='Descriptive all-trial visualization; includes model-fitting trials and does not constitute held-out validation',
        umap_version=umap.__version__)
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Fitting UMAP to all {len(table):,} shapes from {table.unit_index.nunique()} units.', flush=True)
    print(table.groupby('split').size().to_string(), flush=True)
    numba.set_num_threads(cfg.workers)
    np.random.seed(cfg.seed)
    started = time.monotonic()
    model = umap.UMAP(n_neighbors=cfg.neighbors, n_components=2, min_dist=cfg.min_dist,
                      n_epochs=cfg.epochs, metric='euclidean', random_state=None,
                      n_jobs=cfg.workers, low_memory=True, verbose=True,
                      tqdm_kwds={'mininterval': 30, 'leave': False})
    embedding = model.fit_transform(features)
    if embedding.shape != (len(table), 2) or not np.isfinite(embedding).all():
        raise ValueError('UMAP did not produce a complete finite embedding')
    table['umap_1'], table['umap_2'] = embedding.T
    table.to_csv(output/'trial_coordinates.csv', index=False, float_format='%.7g')
    cfg.resolved.elapsed_seconds = round(time.monotonic()-started, 2)
    OmegaConf.save(cfg, output/'config.yaml')
    print('Embedding complete; drawing every point.', flush=True)
    draw(table, cfg, output)
    print(f'Saved {output / "all_trial_shape_umap.png"}', flush=True)
