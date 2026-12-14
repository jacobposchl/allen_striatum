"""Descriptive geometry of observed, trial-baseline-corrected cue responses."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA

from src.data.recording import Recording


CONDITIONS = ['ipsi_reward', 'contra_reward', 'ipsi_omission', 'contra_omission']


def neuron_profiles(spikes, cues, choices, rewards, hemisphere, edges, baseline_seconds):
    """Count half-open time bins and subtract each trial's own pre-cue baseline."""
    baseline = (np.searchsorted(spikes, cues) -
                np.searchsorted(spikes, cues-baseline_seconds)) / baseline_seconds
    counts = np.diff(np.searchsorted(spikes, cues[:, None]+edges[None, :]), axis=1)
    changes = counts/np.diff(edges)[None, :] - baseline[:, None]
    ipsi = 0 if hemisphere == 'Left' else 1
    masks = [(choices == side) & (rewards == reward)
             for side, reward in [(ipsi, 1), (1-ipsi, 1), (ipsi, 0), (1-ipsi, 0)]]
    support = np.array([mask.sum() for mask in masks])
    if (support == 0).any():
        raise ValueError('A neuron has an empty choice/outcome condition')
    return (np.array([changes[mask].mean(axis=0) for mask in masks]),
            np.array([baseline[mask].mean() for mask in masks]), support, baseline.mean())


def extract(cfg):
    source = Path(cfg.source)
    previous = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(source/'units.csv', dtype={'animal': str}, float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    columns = keys+['id', 'animal', 'ccf_acronym', 'label', 'hemisphere', 'decoder_label', 'behavior_rate_hz']
    units = units[columns].copy()
    units['cell_type'] = units.label.replace({'Unlabeled': 'Untagged'})
    if units.duplicated(keys).any() or not units.hemisphere.isin(['Left', 'Right']).all():
        raise ValueError('Require unique units with known hemispheres')
    if not units.ccf_acronym.isin(['CP', 'ACB']).all():
        raise ValueError('Expected the full CP/ACB population')
    trials = pd.read_csv(Path(previous.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    trials = trials.loc[trials.window.eq('0_1s')].copy()
    if trials.duplicated(['recording_id', 'stored_trial_index']).any():
        raise ValueError('Duplicated trials')
    if not trials.animal_response.isin([0, 1]).all() or not trials.rewarded.isin([0, 1]).all():
        raise ValueError('Expected binary choice and outcome values')
    if min(cfg.baseline_seconds, cfg.response_seconds, cfg.bin_seconds) <= 0:
        raise ValueError('Time durations must be positive')
    bins = int(round(cfg.response_seconds/cfg.bin_seconds))
    if not np.isclose(bins*cfg.bin_seconds, cfg.response_seconds):
        raise ValueError('Response duration must be divisible by bin duration')
    edges = np.linspace(0, cfg.response_seconds, bins+1)
    profiles = np.empty((len(units), len(CONDITIONS), bins))
    support_rows = []
    # Independently recomputed prior baselines check source-clock and unit alignment.
    reference = pd.read_csv(source/f'baseline_{cfg.baseline_seconds:g}s_before_cue/neuron_condition_changes_0_1s.csv',
                            float_precision='round_trip').set_index(keys)
    for recording_id, group in units.groupby('recording_id'):
        local = trials.loc[trials.recording_id.eq(recording_id)]
        cues = local.goCue_start_time.to_numpy()
        choices, rewards = local.animal_response.to_numpy(), local.rewarded.to_numpy()
        with Recording(Path(previous.data_root)/(recording_id+'.h5')) as recording:
            origin = recording.info['origin_s']
            supported = np.zeros(len(local), bool)
            for left, right in recording.intervals('full')-origin:
                supported |= (cues-cfg.baseline_seconds >= left) & (cues+cfg.response_seconds <= right)
            if not supported.all():
                raise ValueError('Cue response or baseline exceeds recorded data')
            np.testing.assert_array_equal(recording.units.iloc[group.source_unit_row].id.astype(str), group.id.astype(str))
            for index, neuron in group.iterrows():
                spikes = recording.spikes(int(neuron.source_unit_row))-origin
                profile, baselines, counts, mean_baseline = neuron_profiles(
                    spikes, cues, choices, rewards, neuron.hemisphere, edges, cfg.baseline_seconds)
                profiles[index] = profile
                units.loc[index, 'baseline_hz'] = mean_baseline
                saved = reference.loc[(recording_id, neuron.source_unit_row)]
                for condition, baseline, count in zip(CONDITIONS, baselines, counts):
                    np.testing.assert_allclose(baseline, saved[condition+'_baseline_hz'], atol=1e-10)
                    if count != saved[condition+'_trials']:
                        raise ValueError('Condition trial counts disagree with previous analysis')
                if index == group.index[0] or neuron.hemisphere != group.iloc[0].hemisphere:
                    support_rows.extend(dict(recording_id=recording_id, hemisphere=neuron.hemisphere,
                                             condition=condition, trials=int(count))
                                        for condition, count in zip(CONDITIONS, counts))
        print(f'{recording_id}: {len(group)} units, {len(local)} trials', flush=True)
    if not np.isfinite(profiles).all():
        raise ValueError('Nonfinite response profiles')
    support = pd.DataFrame(support_rows).drop_duplicates()
    return units, edges, profiles.reshape(len(units), -1), support


def plot_maps(units, variance, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    recordings = sorted(units.recording_id.unique())
    session_palette = dict(zip(recordings, plt.get_cmap('tab20').colors))
    cell_palette = {'Untagged': '#B8BDC4', 'D1': '#287CB3', 'D2': '#DE8535'}
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), layout='constrained')
    order = np.random.default_rng(0).permutation(len(units))
    for row, prefix in enumerate(['PC', 'UMAP']):
        x, y = units[f'{prefix}1'].to_numpy(), units[f'{prefix}2'].to_numpy()
        for column, field in enumerate(['cell_type', 'recording_id', 'baseline_hz']):
            ax = axes[row, column]
            if field == 'baseline_hz':
                points = ax.scatter(x[order], y[order], c=units[field].to_numpy()[order], s=10,
                                    cmap='viridis', alpha=.8, linewidths=0)
                fig.colorbar(points, ax=ax, label='Mean pre-cue firing rate (Hz)', shrink=.8)
            else:
                palette = cell_palette if field == 'cell_type' else session_palette
                for label, color in palette.items():
                    keep = units[field].to_numpy()[order] == label
                    indices = order[keep]
                    legend = f'{label} ({len(indices):,})' if field == 'cell_type' else ' · '.join(label.split('_')[:2])
                    ax.scatter(x[indices], y[indices], s=12, color=color, alpha=.65,
                               linewidths=0, label=legend)
                if row == 0 and field == 'cell_type':
                    ax.legend(frameon=False, fontsize=8, loc='upper left')
            xlabel = f'PC1 ({100*variance[0]:.1f}%)' if row == 0 else 'UMAP 1'
            ylabel = f'PC2 ({100*variance[1]:.1f}%)' if row == 0 else 'UMAP 2'
            title = {'cell_type': 'Cell type', 'recording_id': 'Session', 'baseline_hz': 'Baseline firing rate'}[field]
            ax.set(xlabel=xlabel, ylabel=ylabel, title=f'{"PCA" if row == 0 else "UMAP"} · {title}')
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False,
               fontsize=9, title='Animal · session date')
    fig.suptitle(f'Cue-aligned response profiles · {len(units):,} units · {len(recordings)} sessions', fontsize=18)
    fig.savefig(output/'pca_umap.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_variance(variance, output):
    import matplotlib.pyplot as plt

    cumulative = np.cumsum(variance)
    number = np.arange(1, len(variance)+1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout='constrained')
    axes[0].plot(number, 100*cumulative, color='#287CB3', lw=2)
    thresholds = []
    for threshold, color in [(.8, '#388977'), (.9, '#DE8535'), (.95, '#9A63AB')]:
        count = int(np.searchsorted(cumulative, threshold)+1)
        thresholds.append(dict(variance_percent=100*threshold, number_of_pcs=count))
        axes[0].axhline(100*threshold, color=color, ls=':', lw=1)
        axes[0].scatter([count], [100*cumulative[count-1]], color=color,
                        label=f'{100*threshold:g}%: {count} PCs', zorder=3)
    axes[0].legend(frameon=False, loc='lower right')
    axes[0].set(ylabel='Cumulative variance explained (%)', ylim=(0, 101), title='Cumulative variance')
    axes[1].plot(number, 100*variance, color='#287CB3', lw=1.5, marker='.', ms=4)
    axes[1].set(ylabel='Variance explained by each PC (%)', ylim=(0, None), title='Individual components')
    for ax in axes:
        ax.set(xlabel='Number of PCs' if ax == axes[0] else 'Principal component', xlim=(1, len(variance)))
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output/'pca_variance_explained.png', dpi=180, facecolor='white')
    plt.close(fig)
    print('Variance thresholds:', thresholds, flush=True)


def run(cfg):
    import umap

    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    units, edges, features, support = extract(cfg)
    # Center features across neurons; retain Hz amplitude and equal bin/condition weights.
    pca = PCA(svd_solver='full')
    scores = pca.fit_transform(features)
    print(f'PCA: {features.shape}; first two PCs explain {100*pca.explained_variance_ratio_[:2].sum():.2f}%', flush=True)
    print('Fitting CPU UMAP directly to all response values...', flush=True)
    coordinates = umap.UMAP(n_components=2, n_neighbors=cfg.umap_neighbors,
                            min_dist=cfg.umap_min_dist, metric='euclidean',
                            random_state=cfg.seed, n_jobs=1).fit_transform(features)
    if not np.isfinite(scores).all() or not np.isfinite(coordinates).all():
        raise ValueError('Nonfinite coordinates')
    np.testing.assert_allclose(pca.inverse_transform(scores), features, atol=1e-8)
    np.testing.assert_allclose(pca.explained_variance_ratio_.sum(), 1, atol=1e-10)
    score_frame = pd.DataFrame(scores, columns=[f'PC{i+1}' for i in range(scores.shape[1])])
    units = pd.concat([units, score_frame], axis=1)
    units[['UMAP1', 'UMAP2']] = coordinates
    names = [f'{condition}_{start:.1f}_{stop:.1f}s_hz' for condition in CONDITIONS
             for start, stop in zip(edges[:-1], edges[1:])]
    pd.concat([units[['recording_id', 'source_unit_row']], pd.DataFrame(features, columns=names)],
              axis=1).to_csv(output/'response_features.csv', index=False)
    units.to_csv(output/'neuron_coordinates.csv', index=False)
    support.to_csv(output/'condition_trial_counts.csv', index=False)
    pd.DataFrame(dict(number_of_pcs=np.arange(1, scores.shape[1]+1),
                      variance_explained=pca.explained_variance_ratio_,
                      cumulative_variance_explained=np.cumsum(pca.explained_variance_ratio_))).to_csv(
                          output/'pca_variance_explained.csv', index=False)
    pd.DataFrame(pca.components_, columns=names).rename_axis('component_zero_based').to_csv(output/'pca_components.csv')
    OmegaConf.save(cfg, output/'config.yaml')
    plot_maps(units, pca.explained_variance_ratio_, output)
    plot_variance(pca.explained_variance_ratio_, output)
    print(f'Saved {len(units)} units and {features.shape[1]} features per unit to {output}', flush=True)


def six_dimensional_umap(source):
    """Fit six dimensions jointly and display every coordinate pair by animal."""
    from itertools import combinations
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import umap

    source = Path(source)
    cfg = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(source/'neuron_coordinates.csv', dtype={'animal': str})
    features = pd.read_csv(source/'response_features.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    if features.duplicated(keys).any() or units.duplicated(keys).any():
        raise ValueError('Duplicate neuron IDs')
    np.testing.assert_array_equal(units[keys], features[keys])
    values = features.drop(columns=keys).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError('Response features must be finite')
    print(f'Fitting six-dimensional CPU UMAP: {values.shape[0]} units, {values.shape[1]} features', flush=True)
    coordinates = umap.UMAP(n_components=6, n_neighbors=cfg.umap_neighbors,
                            min_dist=cfg.umap_min_dist, metric='euclidean',
                            random_state=cfg.seed, n_jobs=1).fit_transform(values)
    if coordinates.shape != (len(units), 6) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid six-dimensional UMAP coordinates')
    output = source/'umap_6d'
    output.mkdir(exist_ok=True)
    result = units[keys+['animal']].copy()
    result[[f'UMAP{i+1}' for i in range(6)]] = coordinates
    result.to_csv(output/'neuron_coordinates.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(source=str(source.resolve()), n_components=6,
        n_neighbors=cfg.umap_neighbors, min_dist=cfg.umap_min_dist,
        metric='euclidean', seed=cfg.seed)), output/'config.yaml')
    animals = sorted(units.animal.unique())
    palette = dict(zip(animals, ['#287CB3', '#DE8535', '#388977', '#9A63AB']))
    if len(animals) > len(palette):
        raise ValueError('Need additional animal colors')
    order = np.random.default_rng(cfg.seed).permutation(len(units))
    colors = units.animal.map(palette).to_numpy()[order]
    fig, axes = plt.subplots(3, 5, figsize=(19, 11.5), layout='constrained')
    for ax, (first, second) in zip(axes.flat, combinations(range(6), 2)):
        ax.scatter(coordinates[order, first], coordinates[order, second], c=colors,
                   s=6, alpha=.65, linewidths=0)
        ax.set(xlabel=f'UMAP {first+1}', ylabel=f'UMAP {second+1}', aspect='equal')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)
    handles = [Line2D([], [], marker='o', ls='', color=palette[animal], markersize=6,
                      label=f'{animal} ({units.animal.eq(animal).sum():,} units)') for animal in animals]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(animals), frameon=False, title='Animal')
    fig.suptitle(f'Six-dimensional UMAP · cue-aligned responses · {len(units):,} units', fontsize=18)
    fig.savefig(output/'umap_all_pairs_by_animal.png', dpi=180, facecolor='white')
    plt.close(fig)
    print('Animal counts:', units.animal.value_counts().sort_index().to_dict(), flush=True)
    print(f'Saved 15 coordinate-pair panels to {output}', flush=True)


def plot_six_dimensional_anatomy(source):
    """Recolor a fixed six-dimensional embedding using native CCF coordinates."""
    from itertools import combinations
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    source = Path(source)
    cfg = OmegaConf.load(source/'config.yaml')
    output = source/'umap_6d'
    coordinates = pd.read_csv(output/'neuron_coordinates.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    fields = ['ccf_dv', 'ccf_ml', 'ccf_ap']
    metadata = pd.read_csv(Path(cfg.source)/'units.csv', usecols=keys+fields, float_precision='round_trip')
    units = coordinates.merge(metadata, on=keys, how='left', validate='one_to_one', indicator=True, sort=False)
    if not units['_merge'].eq('both').all():
        raise ValueError('Missing anatomical metadata for an embedded unit')
    np.testing.assert_array_equal(units[keys], coordinates[keys])
    if not np.isfinite(units[fields]).all().all():
        raise ValueError('Nonfinite CCF coordinates')
    order = np.random.default_rng(cfg.seed).permutation(len(units))
    embedding = units[[f'UMAP{i+1}' for i in range(6)]].to_numpy()
    for field in fields:
        values = units[field].to_numpy()
        norm = Normalize(vmin=values.min(), vmax=values.max())
        fig, axes = plt.subplots(3, 5, figsize=(19, 11.5), layout='constrained')
        for ax, (first, second) in zip(axes.flat, combinations(range(6), 2)):
            points = ax.scatter(embedding[order, first], embedding[order, second], c=values[order],
                                norm=norm, cmap='viridis', s=6, alpha=.8, linewidths=0)
            ax.set(xlabel=f'UMAP {first+1}', ylabel=f'UMAP {second+1}', aspect='equal')
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
        label = field.replace('_', ' ').upper()
        fig.colorbar(points, ax=axes.ravel().tolist(), label=f'{label} (µm)', shrink=.85, fraction=.025, pad=.02)
        fig.suptitle(f'Six-dimensional UMAP · {label} · {len(units):,} units', fontsize=18)
        fig.savefig(output/f'umap_all_pairs_by_{field}.png', dpi=180, facecolor='white')
        plt.close(fig)
        print(f'{label}: {len(values)} units; range {values.min():g}–{values.max():g} µm', flush=True)


def plot_pc1_firing_rate_diagnostic(source):
    """Describe the existing PC1, signed mean response, and firing-rate relationships."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata, spearmanr

    source = Path(source)
    units = pd.read_csv(source/'neuron_coordinates.csv', float_precision='round_trip')
    features = pd.read_csv(source/'response_features.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    np.testing.assert_array_equal(units[keys], features[keys])
    values = features.drop(columns=keys).to_numpy()
    mean_change = values.mean(axis=1)
    baseline = units.baseline_hz.to_numpy()
    pc1 = units.PC1.to_numpy()
    metrics = []
    for name, first, second in [
        ('PC1 vs signed mean change', pc1, mean_change),
        ('PC1 vs pre-cue baseline', pc1, baseline),
        ('Signed mean change vs pre-cue baseline', mean_change, baseline),
        ('PC1 vs behavior firing rate', pc1, units.behavior_rate_hz),
        ('Absolute mean change vs pre-cue baseline', np.abs(mean_change), baseline),
        ('Absolute PC1 vs pre-cue baseline', np.abs(pc1), baseline),
    ]:
        metrics.append(dict(comparison=name, statistic='Spearman', value=spearmanr(first, second).statistic))
    controls = np.column_stack([np.ones(len(units)), rankdata(baseline)])
    targets = np.column_stack([rankdata(pc1), rankdata(mean_change)])
    residuals = targets-controls@np.linalg.lstsq(controls, targets, rcond=None)[0]
    metrics.append(dict(comparison='PC1 vs mean change adjusting for baseline rank',
                        statistic='Partial rank correlation', value=np.corrcoef(residuals.T)[0, 1]))
    pd.DataFrame(metrics).to_csv(source/'pc1_firing_rate_associations.csv', index=False)
    print(pd.DataFrame(metrics).round(4).to_string(index=False), flush=True)
    components = pd.read_csv(source/'pca_components.csv', index_col=0).to_numpy()
    np.testing.assert_allclose((values-values.mean(0))@components[0], pc1, atol=1e-8)
    cfg = OmegaConf.load(source/'config.yaml')
    loadings = components[0].reshape(4, -1)
    time = (np.arange(loadings.shape[1])+.5)*cfg.bin_seconds
    order = np.random.default_rng(cfg.seed).permutation(len(units))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout='constrained')
    for ax, first, second, xlabel, ylabel, metric in [
        (axes[0, 0], mean_change, pc1, 'Mean response change across conditions and time (Hz)', 'PC1 score', 0),
        (axes[0, 1], baseline, pc1, 'Mean pre-cue baseline firing rate (Hz)', 'PC1 score', 1),
        (axes[1, 0], baseline, mean_change, 'Mean pre-cue baseline firing rate (Hz)', 'Mean response change (Hz)', 2),
    ]:
        ax.scatter(first[order], second[order], s=10, color='#287CB3', alpha=.45, linewidths=0)
        ax.axhline(0, lw=.7, color='#BBBBBB', zorder=0)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f'Spearman ρ = {metrics[metric]["value"]:.3f}')
    ax = axes[1, 1]
    for index, (color, style, label) in enumerate([
        ('#287C61', '-', 'Ipsi · reward'), ('#287C61', '--', 'Contra · reward'),
        ('#9655A0', '-', 'Ipsi · omission'), ('#9655A0', '--', 'Contra · omission'),
    ]):
        ax.plot(time, loadings[index], color=color, ls=style, lw=2, label=label)
    ax.axhline(0, lw=.7, color='#BBBBBB')
    ax.set(xlabel='Time from go cue (s)', ylabel='PC1 loading', title='PC1 temporal weights')
    ax.legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'PC1 and firing-rate change · {len(units):,} units', fontsize=18)
    fig.savefig(source/'pc1_firing_rate_diagnostic.png', dpi=180, facecolor='white')
    plt.close(fig)
