"""UMAP of standardized waveform summaries for tagged and untagged neurons."""
from importlib.metadata import version

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.tuning.cell_type_waveform_distributions import harmonize_waveform_features


def collect_units(cfg):
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError(f'No recordings found in {cfg.recording_root}')
    frames, audits = [], []
    for path in paths:
        with Recording(path) as recording:
            units = recording.units
            quality = unit_filter_mask(units, cfg.unit_filters)
            selected = units.loc[quality & units.ccf_acronym.isin(cfg.regions)]
            features = harmonize_waveform_features(selected, cfg.feature_sources)
            finite = np.isfinite(features[list(cfg.features)].to_numpy(float)).all(axis=1)
            metadata = selected[['global_unit_id', 'source_unit_row', 'animal', 'session',
                                 'ccf_acronym', 'label', 'decoder_label', cfg.unit_filters.qc_field,
                                 'drift_ptp']].rename(columns={'ccf_acronym': 'region'})
            frame = metadata.join(features)
            frame['recording'] = path.stem
            frame['all_features_finite'] = finite
            frame['group'] = np.where(frame.label.eq('Unlabeled'), 'Untagged', frame.region + '-' + frame.label)
            frames.append(frame)
            audit = dict(recording=path.stem, source_identity=recording.identity, source_units=len(units),
                         quality_eligible=int(quality.sum()), anatomy_eligible=len(selected),
                         nonfinite_excluded=int((~finite).sum()), fitted_units=int(finite.sum()))
            for feature in cfg.features:
                audit[feature + '_nonfinite'] = int((~np.isfinite(features[feature])).sum())
            audits.append(audit)
    data = pd.concat(frames, ignore_index=True)
    if data.global_unit_id.duplicated().any():
        raise ValueError('Repeated neuron identities')
    return data, pd.DataFrame(audits)


def draw_overview(data, cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(cfg.figure.width, cfg.figure.height), layout='compressed')
    cell_type_colors = OmegaConf.to_container(cfg.cell_type_colors)
    region_colors = {'CP': '#b58b25', 'ACB': '#467ba1'}
    quality_colors = {'sua': '#4067a0', 'mua': '#c48d50'}
    recordings = sorted(data.recording.unique())
    recording_colors = dict(zip(recordings, plt.get_cmap('tab20').colors))
    panels = [('label', 'Recorded cell types', cell_type_colors),
              ('region', 'Brain region', region_colors),
              ('recording', 'Recording', recording_colors),
              ('decoder_label', 'SUA / MUA', quality_colors)]
    shuffled = data.iloc[np.random.default_rng(cfg.umap.random_state).permutation(len(data))]
    coordinates = data[['umap_1', 'umap_2']].to_numpy()
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    padding = np.maximum((upper-lower)*.06, .1)
    for ax, (field, title, colors) in zip(axes.flat, panels):
        handles = []
        if field == 'label':
            for cell_type, color in colors.items():
                selected = data.loc[data.label.eq(cell_type)]
                if selected.empty:
                    continue
                tagged = cell_type != 'Unlabeled'
                ax.scatter(selected.umap_1, selected.umap_2, c=color, s=30 if tagged else 12,
                           alpha=.95 if tagged else .58, edgecolors='white' if tagged else 'none',
                           linewidths=.35 if tagged else 0, zorder=3 if tagged else 1)
        else:
            ax.scatter(shuffled.umap_1, shuffled.umap_2,
                       c=[colors[label] for label in shuffled[field]], s=16, alpha=.8, linewidths=0)
        for category, color in colors.items():
            count = int(data[field].eq(category).sum())
            if not count:
                continue
            if field == 'recording':
                row = data.loc[data.recording.eq(category)].iloc[0]
                label = f'{str(row.session)[:10]} · {row.animal}'
            elif category == 'Unlabeled':
                label = 'Untagged'
            else:
                label = category.upper() if field == 'decoder_label' else category
            handles.append(Line2D([], [], marker='o', linestyle='', color=color, markersize=6,
                                  label=f'{label} (n = {count})'))
        ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1),
                  fontsize=8.5 if field == 'recording' else 10, borderaxespad=0)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[],
               xlim=(lower[0]-padding[0], upper[0]+padding[0]),
               ylim=(lower[1]-padding[1], upper[1]+padding[1]))
        ax.set_aspect('equal', adjustable='box')
        ax.spines[['left', 'bottom']].set_color('#aeb5bd')
    fig.suptitle(f'Six-feature waveform UMAP · {len(data):,} CP/ACB units', fontsize=18)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    source = OmegaConf.load(resolve(cfg.feature_config))
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters')),
                               'feature_sources': source.feature_sources})
    if len(cfg.features) != 6 or len(set(cfg.features)) != 6 or set(cfg.features) != set(cfg.feature_sources):
        raise ValueError('Expected the six waveform features from the distribution analysis')
    if cfg.preprocessing != 'standardize' or cfg.umap.n_components != 2:
        raise ValueError('This analysis uses standardized features and a two-dimensional UMAP')
    if cfg.umap.n_neighbors < 2 or not 0 <= cfg.umap.min_dist <= 1:
        raise ValueError('Invalid UMAP neighbor count or minimum distance')
    print('Reading recordings and applying the current shared unit filters.', flush=True)
    all_units, audit = collect_units(cfg)
    data = all_units.loc[all_units.all_features_finite].copy()
    if len(data) <= cfg.umap.n_neighbors:
        raise ValueError('UMAP requires more finite-feature neurons than the neighbor count')
    values = data[list(cfg.features)].to_numpy(float)
    scaler = StandardScaler()
    standardized = scaler.fit_transform(values)
    if np.any(scaler.var_ <= 0) or not np.isfinite(standardized).all():
        raise ValueError('Each of the six features must have finite, nonzero variance')
    np.testing.assert_allclose(standardized.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(standardized.std(axis=0), 1, atol=1e-12)
    print(f'Fitting one UMAP on {len(data)} units ({data.group.ne("Untagged").sum()} tagged, '
          f'{data.group.eq("Untagged").sum()} untagged).', flush=True)
    from umap import UMAP
    with threadpool_limits(limits=1):
        coordinates = UMAP(**OmegaConf.to_container(cfg.umap)).fit_transform(standardized)
    if coordinates.shape != (len(data), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    data[['umap_1', 'umap_2']] = coordinates
    for index, feature in enumerate(cfg.features):
        data[feature + '_z'] = standardized[:, index]
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    data.to_csv(output/'neuron_waveform_umap.csv', index=False)
    audit.to_csv(output/'selection_audit.csv', index=False)
    excluded = all_units.loc[~all_units.all_features_finite]
    if len(excluded):
        excluded.to_csv(output/'nonfinite_units.csv', index=False)
    elif (output/'nonfinite_units.csv').exists():
        (output/'nonfinite_units.csv').unlink()
    pd.DataFrame({'feature': list(cfg.features), 'mean': scaler.mean_,
                  'standard_deviation': np.sqrt(scaler.var_)}).to_csv(output/'feature_scaling.csv', index=False)
    cfg['package_versions'] = {name: version(name) for name in ['umap-learn', 'scikit-learn', 'numpy', 'numba']}
    OmegaConf.save(cfg, output/'config.yaml')
    draw_overview(data, cfg, output/'waveform_umap.png')
    print(data.groupby(['region', 'label']).size().to_string(), flush=True)
    print(f'Excluded {len(excluded)} units for nonfinite features. Saved {output / "waveform_umap.png"}', flush=True)
