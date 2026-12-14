"""Embed neurons by signed bout-event peak latencies across matched trials."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from umap import UMAP


def load_features(source):
    trials = pd.read_csv(source / 'pooled_trials/trials.csv')
    if not trials.trial_index.is_unique or not trials.onset_s.is_monotonic_increasing:
        raise ValueError('Trials must be unique and chronologically ordered')
    with np.load(source / 'cache/peak_timing.npz') as cache:
        unit_ids = cache['unit_ids']
    values = np.full((len(unit_ids), len(trials), 2), np.nan)
    filled = np.zeros(len(trials), dtype=bool)
    for outcome in ['rewarded', 'omission']:
        path = source / 'pooled_trials/by_outcome/rolling_1trials/cache' / f'{outcome}_peak_timing.npz'
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache['unit_ids'], unit_ids)
            np.testing.assert_array_equal(cache['event_types'], ['onset', 'offset'])
            locations = pd.Index(trials.trial_index).get_indexer(cache['trial_index'])
            if (locations < 0).any() or filled[locations].any() or len(np.unique(locations)) != len(locations):
                raise ValueError('Invalid trial mapping')
            values[:, locations] = cache['latency_s']
            filled[locations] = True
    if not filled.all() or np.nanmax(abs(values)) > .5 + 1e-8:
        raise ValueError('Incomplete trials or peak latencies outside the search interval')
    metadata = pd.read_csv(source / 'variance_row_order.csv').set_index('id').loc[unit_ids].reset_index()
    metadata = metadata[['id', 'ccf_acronym', 'label']].rename(columns={'id': 'unit_id'})
    return trials, metadata, values


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    trials, metadata, values = load_features(source)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    coverage = np.isfinite(values).mean(axis=1)
    keep = coverage.min(axis=1) >= float(cfg.minimum_coverage_per_event)
    if keep.sum() <= int(cfg.umap_neighbors):
        raise ValueError('Too few eligible neurons')
    metadata['onset_coverage'], metadata['offset_coverage'] = coverage.T
    metadata['included'] = keep
    for index, event in enumerate(['onset', 'offset']):
        observed = np.isfinite(values[:, :, index])
        metadata[f'mean_{event}_s'] = np.divide(
            np.nansum(values[:, :, index], axis=1), observed.sum(axis=1),
            out=np.full(len(values), np.nan), where=observed.sum(axis=1) > 0)
    metadata.to_csv(output / 'neuron_metadata.csv', index=False)
    columns = [f'trial_{int(trial)}_{event}_s' for trial in trials.trial_index for event in ['onset', 'offset']]
    raw = pd.DataFrame(values.reshape(len(values), -1), columns=columns)
    raw.insert(0, 'unit_id', metadata.unit_id.to_numpy())
    raw.to_csv(output / 'neuron_trial_timing_features.csv', index=False)
    trials[['trial_index', 'pooled_trial', 'condition', 'onset_s']].to_csv(output / 'feature_trials.csv', index=False)

    retained = values[keep]
    medians = np.nanmedian(retained, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError('A feature has no observed peaks')
    imputed = np.where(np.isfinite(retained), retained, medians[None])
    np.testing.assert_array_equal(imputed[np.isfinite(retained)], retained[np.isfinite(retained)])
    coordinates, variance, diagnostics = [], [], []
    for name, matrix in [('onset', imputed[:, :, 0]), ('offset', imputed[:, :, 1]),
                         ('combined', imputed.reshape(len(imputed), -1))]:
        print(f'{name}: {matrix.shape[0]} neurons x {matrix.shape[1]} timing features', flush=True)
        pca = PCA(svd_solver='full')
        components = pca.fit_transform(matrix)
        xy = UMAP(n_components=2, n_neighbors=int(cfg.umap_neighbors),
                  min_dist=float(cfg.umap_min_dist), metric='euclidean',
                  random_state=int(cfg.seed), n_jobs=1).fit_transform(matrix)
        if not np.isfinite(components).all() or not np.isfinite(xy).all():
            raise ValueError('Nonfinite projection')
        np.testing.assert_allclose(components[:, :2].var(0, ddof=1), pca.explained_variance_[:2])
        frame = metadata.loc[keep].copy()
        frame['representation'] = name
        frame['pc1'], frame['pc2'] = components[:, :2].T
        frame['umap1'], frame['umap2'] = xy.T
        coordinates.append(frame)
        variance.append(pd.DataFrame({'representation': name, 'component': np.arange(1, len(pca.explained_variance_ratio_) + 1),
            'variance_fraction': pca.explained_variance_ratio_,
            'cumulative_variance_fraction': np.cumsum(pca.explained_variance_ratio_)}))
        for axis in ['pc1', 'pc2', 'umap1', 'umap2']:
            diagnostics.append({'representation': name, 'axis': axis,
                'coverage_spearman_r': spearmanr(frame[axis], frame[['onset_coverage', 'offset_coverage']].mean(axis=1)).statistic})
        diagnostics.append({'representation': name, 'axis': 'pca_radius',
            'coverage_spearman_r': spearmanr(np.linalg.norm(components[:, :2], axis=1),
                frame[['onset_coverage', 'offset_coverage']].mean(axis=1)).statistic})
        np.savez_compressed(cache_dir / f'{name}_projection.npz',
            unit_ids=frame.unit_id.to_numpy(), features_s=matrix, pca_components=pca.components_,
            pca_mean=pca.mean_, pca_scores=components, umap_coordinates=xy)
        print(f'  PC1 + PC2: {pca.explained_variance_ratio_[:2].sum():.1%} variance', flush=True)
    coordinates = pd.concat(coordinates, ignore_index=True)
    variance = pd.concat(variance, ignore_index=True)
    coordinates.to_csv(output / 'projection_coordinates.csv', index=False)
    variance.to_csv(output / 'pca_variance.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output / 'coverage_diagnostics.csv', index=False)
    plot(cfg, coordinates, variance)
    OmegaConf.save(cfg, output / 'config.yaml')
    (output / 'methods.txt').write_text(
        f'December 10; one feature vector per neuron. {len(metadata)} neurons, {len(trials)} chronological '
        'bout-containing trials pooled across choice and outcome. Signed seconds: negative before, positive after. '
        'Combined feature order is onset, offset for trial 1, then onset, offset for trial 2, etc. '
        'Each event has its own peak estimate within +/-0.5 s of that event; these need not be the same spike or peak. '
        'Onset-only and offset-only each use one feature per trial. These are direct timing features, not NuCLR embeddings.\n'
        'Source: rolling_1trials caches. No averaging across trials; existing 100-ms bins and Gaussian sigma 100 ms retained. '
        'Multiple bouts in a trial were averaged before peak extraction. Undefined peaks remain NaN in the saved raw matrix; '
        'boundary peaks are retained. Zero is a valid peak latency, never a missing-value code.\n'
        f'All three projections use the same {keep.sum()} neurons, each with >= '
        f'{float(cfg.minimum_coverage_per_event):.0%} defined peaks for both onset and offset. '
        'For projection only, missing features are filled by that trial/event median across retained neurons. '
        'No row normalization or z-scoring; PCA centers features, UMAP uses Euclidean distance in seconds. '
        'Each representation is fitted independently. PCA and UMAP coordinates are reused across coloring panels. '
        'Point colors show observed (not imputed) mean latencies, anatomy, cell label, or coverage. '
        'Coverage diagnostic plots and correlations expose potential missingness effects; median imputation can shrink '
        'sparsely observed neurons toward central profiles. UMAP proximity is exploratory and does not establish clusters. '
        'Axis correlations are orientation dependent; PCA radius versus coverage is also reported to check central shrinkage. '
        'Original trial identities and conditions are saved in feature_trials.csv.\n')
    print(pd.DataFrame(diagnostics).round(3).to_string(index=False), flush=True)
    print(f'Saved plots and features to {output}', flush=True)


def run_more_dimensions(cfg):
    """Reuse the exact saved feature matrices and PCA, with a separate higher-D UMAP."""
    root = Path(cfg.output)
    output = root / 'higher_dimensions'
    dimensions = int(cfg.projection_dimensions)
    if dimensions < 4 or dimensions % 2:
        raise ValueError('Choose an even number of dimensions, at least four')
    metadata = pd.read_csv(root / 'neuron_metadata.csv').set_index('unit_id')
    previous = pd.read_csv(root / 'projection_coordinates.csv')
    variance = pd.read_csv(root / 'pca_variance.csv')
    frames = []
    for representation in ['onset', 'offset', 'combined']:
        with np.load(root / 'cache' / f'{representation}_projection.npz') as cache:
            unit_ids = cache['unit_ids']
            features = cache['features_s']
            scores = cache['pca_scores'][:, :dimensions]
        if scores.shape[1] != dimensions or dimensions >= len(unit_ids) - 1:
            raise ValueError('Requested more dimensions than supported by the saved data')
        frame = metadata.loc[unit_ids].reset_index()
        original = previous[previous.representation.eq(representation)].set_index('unit_id').loc[unit_ids]
        np.testing.assert_allclose(scores[:, :2], original[['pc1', 'pc2']].to_numpy(), atol=1e-12)
        print(f'{representation}: fitting {dimensions}D UMAP on {features.shape}', flush=True)
        embedding = UMAP(n_components=dimensions, n_neighbors=int(cfg.umap_neighbors),
                         min_dist=float(cfg.umap_min_dist), metric='euclidean',
                         random_state=int(cfg.seed), n_jobs=1).fit_transform(features)
        if not np.isfinite(embedding).all():
            raise ValueError('Nonfinite UMAP coordinates')
        frame['representation'] = representation
        for axis in range(dimensions):
            frame[f'pc{axis + 1}'] = scores[:, axis]
            frame[f'umap{axis + 1}'] = embedding[:, axis]
        frames.append(frame)
        explained = variance[variance.representation.eq(representation)].variance_fraction.to_numpy()[:dimensions]
        print(f'  First {dimensions} PCs explain {explained.sum():.1%}; pairs: '
              + ', '.join(f'{explained[i:i+2].sum():.1%}' for i in range(0, dimensions, 2)), flush=True)
    coordinates = pd.concat(frames, ignore_index=True)
    output.mkdir(exist_ok=True)
    coordinates.to_csv(output / 'projection_coordinates.csv', index=False)
    variance[variance.component.le(dimensions)].to_csv(output / 'pca_variance.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_more_dimensions(cfg, coordinates, variance, output)
    (output / 'methods.txt').write_text(
        f'Reuse the saved neuron timing feature matrices, unit selection, median imputation, and PCA scores. '
        f'Plot consecutive component pairs through dimension {dimensions}. '
        f'Fit a separate {dimensions}-dimensional Euclidean UMAP to each full feature matrix (onset, offset, combined). '
        'UMAP is fitted to the timing features, not the plotted PCA scores. All UMAP axis pairs for a '
        'representation come from the same higher-dimensional fit; it differs from the earlier 2D fit. '
        'UMAP axes are not ranked by explained variance and their orientation is arbitrary. '
        'Combined onset- and offset-colored rows use identical coordinates. Colors are observed mean signed '
        'latencies in seconds; they do not summarize every trial-dependent pattern in the input. '
        'PCA axis labels show fractions of total imputed-feature variance. See parent methods.txt for '
        'peak estimation, missing-data handling, and interpretation limits.\n')
    print(f'Saved additional axes to {output}', flush=True)


def recolor_more_dimensions(cfg):
    output = Path(cfg.output) / 'higher_dimensions'
    saved_cfg = OmegaConf.load(output / 'config.yaml')
    coordinates = pd.read_csv(output / 'projection_coordinates.csv')
    variance = pd.read_csv(output / 'pca_variance.csv')
    for kind in ['anatomy', 'cell_type', 'coverage']:
        plot_more_dimensions(saved_cfg, coordinates, variance, output, kind=kind)
    print(f'Saved anatomy, cell-type, and coverage colors with unchanged coordinates to {output}', flush=True)


def plot_more_dimensions(cfg, coordinates, variance, output, kind='timing'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    dimensions = int(cfg.projection_dimensions)
    rows = ([('onset', 'onset'), ('offset', 'offset'), ('combined', 'onset'), ('combined', 'offset')]
            if kind == 'timing' else [('onset', None), ('offset', None), ('combined', None)])
    labels = {'onset': 'Onset features', 'offset': 'Offset features', 'combined': 'Combined features'}
    palettes = {'anatomy': {'CP': '#c99516', 'ACB': '#344e67'},
                'cell_type': {'Unlabeled': '#bcbcbc', 'D1': '#8033a0', 'D2': '#008c3b'}}
    fields = {'anatomy': 'ccf_acronym', 'cell_type': 'label'}
    color_titles = {'timing': 'Mean peak latency', 'anatomy': 'Anatomical region',
                    'cell_type': 'Recorded cell type', 'coverage': 'Defined-peak coverage'}
    for method in ['PCA', 'UMAP']:
        fig, axes = plt.subplots(len(rows), dimensions // 2, figsize=(4.8 * (dimensions // 2), 3.6 * len(rows) + 1), squeeze=False)
        fig.subplots_adjust(left=.095, right=.98, top=.86, bottom=.09, wspace=.24, hspace=.37)
        for row, (representation, event) in enumerate(rows):
            part = coordinates[coordinates.representation.eq(representation)]
            fractions = variance[variance.representation.eq(representation)].variance_fraction.to_numpy()
            for column, first in enumerate(range(1, dimensions, 2)):
                ax = axes[row, column]
                prefix = 'pc' if method == 'PCA' else 'umap'
                x, y = f'{prefix}{first}', f'{prefix}{first+1}'
                if kind in palettes:
                    if not set(part[fields[kind]]).issubset(palettes[kind]):
                        raise ValueError(f'Unexpected metadata categories for {kind}')
                    for label, color in palettes[kind].items():
                        selected = part[part[fields[kind]].eq(label)]
                        ax.scatter(selected[x], selected[y], c=color, s=33, edgecolors='none')
                else:
                    colors = (part[f'mean_{event}_s'] if kind == 'timing'
                              else part[['onset_coverage', 'offset_coverage']].mean(axis=1))
                    norm = (Normalize(-float(cfg.mean_color_limit_s), float(cfg.mean_color_limit_s))
                            if kind == 'timing' else Normalize(float(cfg.minimum_coverage_per_event), 1))
                    artist = ax.scatter(part[x], part[y], c=colors, s=33,
                                        cmap='RdBu_r' if kind == 'timing' else 'viridis',
                                        norm=norm, edgecolors='none')
                if method == 'PCA':
                    ax.set_xlabel(f'PC{first} ({fractions[first-1]:.1%})')
                    ax.set_ylabel(f'PC{first+1} ({fractions[first]:.1%})')
                else:
                    ax.set_xlabel(f'UMAP {first}'); ax.set_ylabel(f'UMAP {first+1}')
                if row == 0:
                    ax.set_title(f'Axes {first} and {first+1}', fontsize=14, pad=12)
                ax.set_xticks([]); ax.set_yticks([])
                ax.spines[['top', 'right']].set_visible(False)
            row_label = labels[representation] + (f'\nColor: mean {event} peak' if kind == 'timing' else '')
            axes[row, 0].text(-.3, .5, row_label,
                              transform=axes[row, 0].transAxes, rotation=90, ha='center', va='center', fontsize=12)
        fig.suptitle(f'December 10 · Trial-by-trial neuron timing · {method} axes 1–{dimensions}', fontsize=20, y=.97)
        subtitle = (f'Same PCA as before · Axis percentages = explained variance' if method == 'PCA'
                    else f'One {dimensions}D UMAP fit per feature set · Axes are not ranked by explained variance')
        fig.text(.5, .935, subtitle, ha='center', fontsize=12)
        fig.text(.5, .905, f'{coordinates.unit_id.nunique()} neurons · One point = one neuron · {color_titles[kind]}', ha='center', fontsize=11)
        if kind in palettes:
            unique = coordinates.drop_duplicates('unit_id')
            handles = [Line2D([], [], marker='o', linestyle='none', color=color,
                       label=f'{label} ({unique[fields[kind]].eq(label).sum()})', markersize=8)
                       for label, color in palettes[kind].items()]
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .025),
                       frameon=False, ncol=len(handles), fontsize=12)
        else:
            cax = fig.add_axes([.34, .04, .34, .013])
            cb = fig.colorbar(artist, cax=cax, orientation='horizontal', extend='both' if kind == 'timing' else 'neither')
            cb.set_label('Observed mean peak latency (s) · before ← 0 → after' if kind == 'timing'
                         else 'Fraction of trial/event peaks defined (onset and offset combined)')
        suffix = '' if kind == 'timing' else f'_{kind}'
        fig.savefig(output / f'neuron_timing_{method.lower()}_axes{suffix}.png', dpi=int(cfg.dpi), facecolor='white')
        plt.close(fig)


def plot(cfg, coordinates, variance):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    output = Path(cfg.output)
    representations = ['onset', 'offset', 'combined']
    titles = {'onset': 'Onset features', 'offset': 'Offset features', 'combined': 'Onset + offset features'}
    count = coordinates.unit_id.nunique()
    for kind in ['timing', 'labels', 'coverage']:
        ncols = 2 if kind == 'coverage' else 4
        fig, axes = plt.subplots(3, ncols, figsize=(5 * ncols, 12), squeeze=False)
        fig.subplots_adjust(left=.1 if kind == 'coverage' else .065, right=.98, top=.88, bottom=.11, wspace=.24, hspace=.34)
        for row, representation in enumerate(representations):
            frame = coordinates[coordinates.representation.eq(representation)]
            fractions = variance[variance.representation.eq(representation)].variance_fraction.to_numpy()
            for col in range(ncols):
                method = ('PCA' if col < 2 else 'UMAP') if kind != 'coverage' else ['PCA', 'UMAP'][col]
                x, y = ('pc1', 'pc2') if method == 'PCA' else ('umap1', 'umap2')
                ax = axes[row, col]
                if kind == 'timing':
                    event = ['onset', 'offset'][col % 2]
                    artist = ax.scatter(frame[x], frame[y], c=frame[f'mean_{event}_s'], s=30,
                                        cmap='RdBu_r', norm=Normalize(-float(cfg.mean_color_limit_s), float(cfg.mean_color_limit_s)),
                                        edgecolors='none', alpha=1)
                    subtitle = f'{method} · Mean {event} peak'
                elif kind == 'labels':
                    field = ['ccf_acronym', 'label'][col % 2]
                    palette = {'CP': '#c99516', 'ACB': '#344e67'} if field == 'ccf_acronym' else {
                        'Unlabeled': '#bcbcbc', 'D1': '#8033a0', 'D2': '#008c3b'}
                    for label, color in palette.items():
                        part = frame[frame[field].eq(label)]
                        ax.scatter(part[x], part[y], c=color, s=30, edgecolors='none', label=f'{label} ({len(part)})', alpha=.9)
                    ax.legend(frameon=False, fontsize=8, loc='best')
                    subtitle = f'{method} · ' + ('Anatomy' if col % 2 == 0 else 'Cell label')
                else:
                    artist = ax.scatter(frame[x], frame[y], c=frame[['onset_coverage', 'offset_coverage']].mean(axis=1),
                                        s=35, cmap='viridis', norm=Normalize(float(cfg.minimum_coverage_per_event), 1), edgecolors='none')
                    subtitle = f'{method} · Defined-peak coverage'
                ax.set_title(subtitle, fontsize=12)
                if method == 'PCA':
                    ax.set_xlabel(f'PC1 ({fractions[0]:.1%})')
                    ax.set_ylabel(f'PC2 ({fractions[1]:.1%})')
                else:
                    ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2')
                ax.set_xticks([]); ax.set_yticks([])
                ax.spines[['top', 'right']].set_visible(False)
            axes[row, 0].text(-.18, .5, titles[representation], rotation=90,
                              va='center', ha='center', transform=axes[row, 0].transAxes, fontsize=13)
        fig.suptitle('December 10 · Neurons represented by trial-by-trial peak timing', fontsize=19, y=.97)
        fig.text(.5, .925, f'One point = one neuron · {count} neurons · 522 trials pooled across choice/outcome · No trial averaging', ha='center', fontsize=11)
        if kind != 'labels':
            cax = fig.add_axes([.33, .047, .36, .014])
            cb = fig.colorbar(artist, cax=cax, orientation='horizontal', extend='both' if kind == 'timing' else 'neither')
            cb.set_label('Observed mean peak latency (s) · before ← 0 → after' if kind == 'timing'
                         else 'Fraction of trial/event peaks defined')
        fig.savefig(output / f'neuron_timing_{kind}.png', dpi=int(cfg.dpi), facecolor='white')
        plt.close(fig)
