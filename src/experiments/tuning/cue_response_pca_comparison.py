"""Amplitude and temporal-basis sensitivity of observed cue-response geometry."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.interpolate import BSpline
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA


CONDITIONS = ['Ipsi · reward', 'Contra · reward', 'Ipsi · omission', 'Contra · omission']
COLORS = ['#287C61', '#287C61', '#9655A0', '#9655A0']
STYLES = ['-', '--', '-', '--']


def temporal_basis(time, duration, count):
    """Orthonormal cubic splines under equal-bin discrete integration weights."""
    if not 4 <= count <= len(time):
        raise ValueError('Spline basis count must be between 4 and number of bins')
    interior = np.linspace(0, duration, count-2)[1:-1]
    knots = np.r_[np.zeros(4), interior, np.full(4, duration)]
    design = BSpline.design_matrix(time, knots, k=3).toarray()
    basis, _ = np.linalg.qr(design)
    np.testing.assert_allclose(basis.T@basis, np.eye(count), atol=1e-12)
    # Constant and cubic trends must survive projection; conditions remain separate.
    for degree in range(4):
        values = (time/duration)**degree
        np.testing.assert_allclose(basis@(basis.T@values), values, atol=1e-12)
    return basis


def fit_representation(values, basis):
    centered = values-values.mean(0)
    total = np.sum(centered**2)/(len(values)-1)
    coefficients = (values.reshape(len(values), 4, -1)@basis).reshape(len(values), -1)
    pca = PCA(svd_solver='full').fit(coefficients)
    scores = pca.transform(coefficients)
    components = (pca.components_.reshape(-1, 4, basis.shape[1])@basis.T).reshape(len(pca.components_), -1)
    # Orient signed responses consistently while preserving the PCA fit.
    sign = np.where(components.sum(1) < 0, -1, 1)
    components *= sign[:, None]
    scores *= sign[None, :]
    recovered = scores@components
    expected = ((centered.reshape(len(values), 4, -1)@basis)@basis.T).reshape(values.shape)
    np.testing.assert_allclose(recovered, expected, atol=1e-9)
    np.testing.assert_allclose(components@components.T, np.eye(len(components)), atol=1e-10)
    fraction = pca.explained_variance_/total
    np.testing.assert_allclose(fraction.sum(), np.sum(expected**2)/np.sum(centered**2), atol=1e-10)
    return dict(scores=scores, components=components, fraction=fraction,
                within_fraction=pca.explained_variance_ratio_, geometry=coefficients,
                centered_energy=np.sum(centered**2, axis=1))


def neighbor_summary(geometry, units, neighbors, seed):
    session = units.recording_id.to_numpy()
    animal = units.animal.to_numpy()
    same_session = session[:, None] == session[None, :]
    same_animal = animal[:, None] == animal[None, :]
    distances = cdist(geometry, geometry)
    np.fill_diagonal(distances, np.inf)
    permutation = np.random.default_rng(seed).permutation(len(units))
    nearest = permutation[np.argsort(distances[:, permutation], axis=1, kind='stable')[:, :neighbors]]
    rows = np.arange(len(units))[:, None]
    local_session = same_session[rows, nearest].mean()
    distances[same_session] = np.inf
    other = permutation[np.argsort(distances[:, permutation], axis=1, kind='stable')[:, :neighbors]]
    cross_animal = same_animal[rows, other].mean()
    return nearest, local_session, cross_animal


def plot_components(fits, time, scaled, output, count):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    keys = ['scaled_ordinary', 'scaled_smooth'] if scaled else ['raw_ordinary', 'raw_smooth']
    fig, axes = plt.subplots(2, count, figsize=(22, 7.2), layout='constrained', sharex=True)
    for row, key in enumerate(keys):
        fit = fits[key]
        for component in range(count):
            ax = axes[row, component]
            curves = fit['components'][component].reshape(4, -1)
            for curve, color, style in zip(curves, COLORS, STYLES):
                ax.plot(time, curve, color=color, ls=style, lw=1.6)
            ax.axhline(0, color='#BBBBBB', lw=.6)
            ax.set_title(f'PC{component+1} · {100*fit["fraction"][component]:.1f}%', fontsize=11)
            if row == 1:
                ax.set_xlabel('Time from cue (s)')
            if component == 0:
                ax.set_ylabel(f'{"Ordinary" if row == 0 else "Smooth"} PCA\nPC loading')
            ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], color=c, ls=s, lw=2, label=l) for c, s, l in zip(COLORS, STYLES, CONDITIONS)]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle(f'Leading temporal patterns · {"amplitude-scaled" if scaled else "raw-Hz"} responses', fontsize=18)
    fig.savefig(output/f'pc_patterns_{"scaled" if scaled else "raw"}.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_comparison(fits, summary, output):
    import matplotlib.pyplot as plt

    palette = dict(raw_ordinary='#287CB3', raw_smooth='#49A5C5',
                   scaled_ordinary='#DE8535', scaled_smooth='#A65B29')
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3), layout='constrained')
    for key, fit in fits.items():
        number = np.arange(1, len(fit['fraction'])+1)
        axes[0].plot(np.r_[0, number], np.r_[0, np.cumsum(fit['fraction'])*100],
                     color=palette[key], label=fit['label'], lw=2)
    axes[0].axhline(90, color='#AAAAAA', ls=':', lw=.8)
    axes[0].set(xlabel='Number of PCs', ylabel='Variance of input profiles recovered (%)',
                xlim=(0, 60), ylim=(0, 101), title='Reconstruction of each input representation')
    positions = np.arange(len(summary))
    colors = [palette[key] for key in fits]
    axes[1].bar(positions, 100*summary.top_one_percent_variance, color=colors)
    axes[1].set(ylabel='Share of total input variance (%)', title='Contribution of the top 1% of units')
    axes[2].bar(positions, 100*summary.same_session_neighbors, color=colors)
    axes[2].axhline(100*summary.chance_session.iloc[0], color='#555555', ls='--', lw=1, label='Population-size expectation')
    axes[2].set(ylabel='Same-session neighbors (%)', title='30 nearest neighbors in each representation')
    axes[2].legend(frameon=False, fontsize=9)
    for ax in axes[1:]:
        ax.set_xticks(positions, ['Raw\nordinary', 'Raw\nsmooth', 'Scaled\nordinary', 'Scaled\nsmooth'])
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle('Response PCA: amplitude scaling and temporal smoothing', fontsize=18)
    fig.savefig(output/'pca_comparison.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_observed_pc1(fits, values, time, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(4, 3, figsize=(14, 13), layout='constrained', sharex=True)
    n = len(values)
    for row, fit in enumerate(fits.values()):
        ordered = np.argsort(fit['scores'][:, 0], kind='stable')
        for col, (lower, upper, label) in enumerate([(0, .2, 'Lowest 20%'), (.4, .6, 'Middle 20%'), (.8, 1, 'Highest 20%')]):
            selected = ordered[int(n*lower):int(n*upper)]
            curves = values[selected].reshape(len(selected), 4, -1)
            mean, spread = curves.mean(0), curves.std(0, ddof=1)
            ax = axes[row, col]
            for condition, (color, style) in enumerate(zip(COLORS, STYLES)):
                ax.fill_between(time, mean[condition]-spread[condition], mean[condition]+spread[condition],
                                color=color, alpha=.09, linewidth=0)
                ax.plot(time, mean[condition], color=color, ls=style, lw=1.6)
            ax.axhline(0, color='#AAAAAA', lw=.6)
            ax.set_title(f'{label} of PC1 · {len(selected)} units', fontsize=10)
            if col == 0:
                ax.set_ylabel(f'{fit["label"]}\nObserved change (Hz)')
            if row == 3:
                ax.set_xlabel('Time from cue (s)')
            ax.spines[['top', 'right']].set_visible(False)
        low = min(ax.get_ylim()[0] for ax in axes[row])
        high = max(ax.get_ylim()[1] for ax in axes[row])
        for ax in axes[row]:
            ax.set_ylim(low, high)
    handles = [Line2D([], [], color=c, ls=s, label=l) for c, s, l in zip(COLORS, STYLES, CONDITIONS)]
    handles.append(Patch(color='#777777', alpha=.15, label='±1 SD across units'))
    fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False, fontsize=9)
    fig.suptitle('Observed responses along PC1', fontsize=18)
    fig.savefig(output/'observed_responses_along_pc1.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    import matplotlib
    matplotlib.use('Agg')

    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    original_cfg = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(source/'neuron_coordinates.csv', float_precision='round_trip')
    features = pd.read_csv(source/'response_features.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    np.testing.assert_array_equal(units[keys], features[keys])
    values = features.drop(columns=keys).to_numpy()
    if values.shape[1] % 4 or not np.isfinite(values).all() or cfg.amplitude_floor_hz <= 0:
        raise ValueError('Require finite four-condition profiles and positive amplitude floor')
    bins = values.shape[1]//4
    time = (np.arange(bins)+.5)*original_cfg.bin_seconds
    rms = np.sqrt(np.mean(values**2, axis=1))
    scaled = values/np.maximum(rms, cfg.amplitude_floor_hz)[:, None]
    basis = temporal_basis(time, original_cfg.response_seconds, cfg.spline_basis_count)
    fits = {}
    definitions = [('raw_ordinary', 'Raw · ordinary', values, np.eye(bins)),
                   ('raw_smooth', 'Raw · smooth', values, basis),
                   ('scaled_ordinary', 'Scaled · ordinary', scaled, np.eye(bins)),
                   ('scaled_smooth', 'Scaled · smooth', scaled, basis)]
    summaries, variance_rows, loading_rows, sensitivity = [], [], [], []
    score_frames = [units[keys].copy()]
    counts = units.recording_id.map(units.recording_id.value_counts()).to_numpy()
    chance = ((counts-1)/(len(units)-1)).mean()
    nearest_reference = None
    for key, label, representation, temporal in definitions:
        fit = fit_representation(representation, temporal)
        fit['label'] = label
        fits[key] = fit
        nearest, same_session, cross_animal = neighbor_summary(fit['geometry'], units, cfg.neighbors, cfg.seed)
        if nearest_reference is None:
            nearest_reference = nearest
        overlap = np.mean([len(set(a)&set(b))/cfg.neighbors for a, b in zip(nearest, nearest_reference)])
        cumulative = np.cumsum(fit['fraction'])
        threshold = int(np.searchsorted(cumulative, .9)+1) if cumulative[-1] >= .9 else np.nan
        energy = fit['centered_energy']
        summaries.append(dict(method=key, retained_input_variance=cumulative[-1],
            pc1_input_variance=fit['fraction'][0], pcs_for_90_percent_input=threshold,
            top_one_percent_variance=np.sort(energy)[-int(np.ceil(.01*len(units))):].sum()/energy.sum(),
            same_session_neighbors=same_session, chance_session=chance,
            same_animal_other_session_neighbors=cross_animal, raw_neighbor_overlap=overlap,
            pc1_baseline_spearman=spearmanr(fit['scores'][:, 0], units.baseline_hz).statistic,
            pc1_original_mean_change_spearman=spearmanr(fit['scores'][:, 0], values.mean(1)).statistic))
        score_frames.append(pd.DataFrame(fit['scores'][:, :cfg.display_components],
                                        columns=[f'{key}_PC{i+1}' for i in range(cfg.display_components)]))
        variance_rows.extend(dict(method=key, pc=i+1, fraction_of_input=float(fraction),
                                  cumulative_fraction_of_input=float(cumulative[i]),
                                  fraction_within_representation=float(fit['within_fraction'][i]))
                             for i, fraction in enumerate(fit['fraction']))
        for component in range(cfg.display_components):
            for condition, curve in zip(CONDITIONS, fit['components'][component].reshape(4, bins)):
                loading_rows.extend(dict(method=key, pc=component+1, condition=condition, time_s=t, loading=v)
                                    for t, v in zip(time, curve))
        print(f'{label}: retained {100*cumulative[-1]:.1f}%, PC1 {100*fit["fraction"][0]:.1f}%, 90% at {threshold} PCs', flush=True)
    np.testing.assert_allclose(fits['raw_ordinary']['fraction'],
        pd.read_csv(source/'pca_variance_explained.csv').variance_explained, atol=1e-10)
    for floor in [None]+list(cfg.amplitude_floor_sensitivity_hz):
        representation = values if floor is None else values/np.maximum(rms, floor)[:, None]
        reference = fit_representation(representation, np.eye(bins))
        for count in [bins]+list(cfg.spline_basis_sensitivity):
            temporal = np.eye(bins) if count == bins else temporal_basis(time, original_cfg.response_seconds, count)
            fit = reference if count == bins else fit_representation(representation, temporal)
            similarity = np.linalg.svd(reference['components'][:6]@fit['components'][:6].T, compute_uv=False)
            cumulative = np.cumsum(fit['fraction'])
            sensitivity.append(dict(amplitude_floor_hz=floor, basis_count=count,
                retained_input_variance=cumulative[-1], pc1_input_variance=fit['fraction'][0],
                pcs_for_90_percent_input=int(np.searchsorted(cumulative,.9)+1) if cumulative[-1]>=.9 else np.nan,
                first_six_subspace_mean_cosine=similarity.mean(),
                pc1_similarity_to_ordinary=abs(reference['components'][0]@fit['components'][0])))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'comparison_summary.csv', index=False)
    pd.DataFrame(variance_rows).to_csv(output/'variance_explained.csv', index=False)
    pd.DataFrame(loading_rows).to_csv(output/'component_timecourses.csv', index=False)
    pd.DataFrame(sensitivity).to_csv(output/'sensitivity.csv', index=False)
    pd.concat(score_frames, axis=1).to_csv(output/'neuron_scores.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    plot_components(fits, time, False, output, cfg.display_components)
    plot_components(fits, time, True, output, cfg.display_components)
    plot_comparison(fits, summary, output)
    plot_observed_pc1(fits, values, time, output)
    print(summary.round(4).to_string(index=False), flush=True)
    print('Sensitivity:', pd.DataFrame(sensitivity).round(4).to_string(index=False), flush=True)
    print(f'Saved comparison to {output}', flush=True)


def plot_first_ten_pc_umaps(cfg):
    """Embed unwhitened first-ten-PC vectors from raw and amplitude-scaled profiles."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import umap

    source = Path(cfg.source)
    original_cfg = OmegaConf.load(source/'config.yaml')
    units = pd.read_csv(source/'neuron_coordinates.csv', dtype={'animal': str}, float_precision='round_trip')
    features = pd.read_csv(source/'response_features.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    np.testing.assert_array_equal(units[keys], features[keys])
    values = features.drop(columns=keys).to_numpy()
    rms = np.sqrt(np.mean(values**2, axis=1))
    scaled = values/np.maximum(rms, cfg.amplitude_floor_hz)[:, None]
    scaled_fit = fit_representation(scaled, np.eye(values.shape[1]//4))
    saved = pd.read_csv(Path(cfg.output)/'neuron_scores.csv', float_precision='round_trip')
    np.testing.assert_array_equal(units[keys], saved[keys])
    np.testing.assert_allclose(scaled_fit['scores'][:, :cfg.display_components],
        saved[[f'scaled_ordinary_PC{i+1}' for i in range(cfg.display_components)]], atol=1e-8)
    raw_variance = pd.read_csv(source/'pca_variance_explained.csv').variance_explained.to_numpy()
    definitions = [('raw', 'Raw-Hz PCA', units[[f'PC{i}' for i in range(1, 11)]].to_numpy(), raw_variance[:10].sum()),
                   ('scaled', 'Amplitude-scaled PCA', scaled_fit['scores'][:, :10], scaled_fit['fraction'][:10].sum())]
    output = Path(cfg.output)/'umap_first10'
    output.mkdir(exist_ok=True)
    animals = sorted(units.animal.unique())
    palette = dict(zip(animals, ['#287CB3', '#DE8535', '#388977', '#9A63AB']))
    if len(palette) != len(animals):
        raise ValueError('Need additional animal colors')
    order = np.random.default_rng(cfg.seed).permutation(len(units))
    colors = units.animal.map(palette).to_numpy()[order]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout='constrained')
    frames, summaries = [], []
    for ax, (name, label, scores, retained) in zip(axes, definitions):
        print(f'{label}: ten PCs retain {100*retained:.2f}% variance; fitting CPU UMAP', flush=True)
        coordinates = umap.UMAP(n_components=2, n_neighbors=original_cfg.umap_neighbors,
            min_dist=original_cfg.umap_min_dist, metric='euclidean',
            random_state=cfg.seed, n_jobs=1).fit_transform(scores)
        if scores.shape != (len(units), 10) or not np.isfinite(coordinates).all():
            raise ValueError('Invalid PCA input or UMAP coordinates')
        frame = units[keys+['animal']].copy()
        frame['representation'] = name
        frame[[f'PC{i}' for i in range(1, 11)]] = scores
        frame[['UMAP1', 'UMAP2']] = coordinates
        frames.append(frame)
        summaries.append(dict(representation=name, pc_count=10, retained_variance=retained))
        ax.scatter(coordinates[order, 0], coordinates[order, 1], c=colors, s=11, alpha=.7, linewidths=0)
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title=f'{label} · 10 PCs retain {100*retained:.1f}% variance', aspect='equal')
        ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], marker='o', ls='', color=palette[animal],
                      label=f'{animal} ({units.animal.eq(animal).sum():,} units)') for animal in animals]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(animals), frameon=False, title='Animal')
    fig.suptitle(f'UMAP of the first 10 PC scores · {len(units):,} units', fontsize=18)
    fig.savefig(output/'umap_by_animal.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.concat(frames, ignore_index=True).to_csv(output/'neuron_coordinates.csv', index=False)
    pd.DataFrame(summaries).to_csv(output/'retained_variance.csv', index=False)
    OmegaConf.save(OmegaConf.create(dict(source=str(source.resolve()), pc_count=10, whitening=False,
        smoothing=False, amplitude_floor_hz=cfg.amplitude_floor_hz, umap_components=2,
        umap_neighbors=original_cfg.umap_neighbors, umap_min_dist=original_cfg.umap_min_dist,
        metric='euclidean', seed=cfg.seed)), output/'config.yaml')
    print(f'Saved first-ten-PC UMAP comparison to {output}', flush=True)


def plot_first_ten_pc_colorways(cfg, firing_rate_only=False):
    """Annotate fixed PCA-to-UMAP coordinates without changing their geometry."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LogNorm
    from matplotlib.lines import Line2D

    source = Path(cfg.source)
    source_cfg = OmegaConf.load(source/'config.yaml')
    output = Path(cfg.output)/'umap_first10'
    coordinates = pd.read_csv(output/'neuron_coordinates.csv', float_precision='round_trip')
    keys = ['recording_id', 'source_unit_row']
    fields = ['label', 'ccf_dv', 'ccf_ml', 'ccf_ap', 'behavior_rate_hz']
    metadata = pd.read_csv(Path(source_cfg.source)/'units.csv', usecols=keys+fields, float_precision='round_trip')
    if coordinates.duplicated(keys+['representation']).any():
        raise ValueError('Duplicate embedded units')
    units = coordinates.merge(metadata, on=keys, how='left', validate='many_to_one', indicator=True, sort=False)
    np.testing.assert_array_equal(units[keys+['representation']], coordinates[keys+['representation']])
    if not units['_merge'].eq('both').all() or not np.isfinite(units[fields[1:]]).all().all():
        raise ValueError('Missing or nonfinite metadata')
    units['cell_type'] = units.label.replace({'Unlabeled': 'Untagged'})
    palette = {'Untagged': '#B8BDC4', 'D1': '#287CB3', 'D2': '#DE8535'}
    if not units.cell_type.isin(palette).all():
        raise ValueError('Unknown cell-type labels')
    representations = [('raw', 'Raw-Hz PCA'), ('scaled', 'Amplitude-scaled PCA')]
    raw = units.loc[units.representation.eq('raw')]
    for name, _ in representations:
        np.testing.assert_array_equal(raw[keys], units.loc[units.representation.eq(name), keys])
    colorways = [('cell_type', 'Cell type', None), ('ccf_dv', 'CCF DV', 'CCF DV (µm)'),
                ('ccf_ml', 'CCF ML', 'CCF ML (µm)'), ('ccf_ap', 'CCF AP', 'CCF AP (µm)'),
                ('behavior_rate_hz', 'Mean firing rate', 'Mean behavioral firing rate (Hz)')]
    if firing_rate_only:
        colorways = [colorways[-1]]
    for field, title, colorbar_label in colorways:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout='constrained')
        norm = None if field == 'cell_type' else Normalize(raw[field].min(), raw[field].max())
        log_rate = field == 'behavior_rate_hz'
        if log_rate:
            low, high = np.percentile(raw[field], list(cfg.color_percentiles))
            if not 0 < low < high:
                raise ValueError('Log firing-rate percentile limits must be positive and distinct')
            norm = LogNorm(low, high, clip=True)
            title = 'Mean firing rate · log scale'
            colorbar_label = 'Mean behavioral firing rate (Hz; log scale)'
            print(f'Log FR limits: {low:.8g}–{high:.8g} Hz; zeros map to lower color', flush=True)
        for ax, (name, label) in zip(axes, representations):
            local = units.loc[units.representation.eq(name)]
            local = local.iloc[np.random.default_rng(cfg.seed).permutation(len(local))]
            if field == 'cell_type':
                for category, color in palette.items():
                    points = local.loc[local.cell_type.eq(category)]
                    ax.scatter(points.UMAP1, points.UMAP2, color=color, s=12, alpha=.7, linewidths=0)
            else:
                colors = local[field].clip(low, high) if log_rate else local[field]
                points = ax.scatter(local.UMAP1, local.UMAP2, c=colors, norm=norm,
                                    cmap='viridis', s=11, alpha=.85, linewidths=0)
            ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title=label, aspect='equal')
            ax.spines[['top', 'right']].set_visible(False)
        if field == 'cell_type':
            handles = [Line2D([], [], marker='o', ls='', color=palette[category],
                              label=f'{category} ({raw.cell_type.eq(category).sum():,})')
                       for category in ['D1', 'D2', 'Untagged']]
            fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
        else:
            bar = fig.colorbar(points, ax=axes.tolist(), label=colorbar_label, fraction=.025,
                               pad=.02, shrink=.85, extend='both' if log_rate else 'neither')
            if log_rate:
                ticks = sorted(set([low, high]+[value for value in [.03, .1, .3, 1., 3., 10.] if low*1.1 < value < high/1.1]))
                bar.set_ticks(ticks)
                bar.set_ticklabels([f'{value:.3g}' for value in ticks])
                bar.minorticks_off()
        fig.suptitle(f'UMAP of the first 10 PC scores · {title} · {len(raw):,} units', fontsize=17)
        suffix = '_log_p05_p95' if log_rate else ''
        fig.savefig(output/f'umap_by_{field}{suffix}.png', dpi=180, facecolor='white')
        plt.close(fig)
        print(f'Saved {field}: {len(raw)} matched units in both representations', flush=True)
    print('Cell types:', raw.cell_type.value_counts().to_dict(), flush=True)
    print('Mean FR range (Hz):', raw.behavior_rate_hz.min(), raw.behavior_rate_hz.max(), flush=True)


def plot_first_ten_pc_score_maps(cfg):
    """Color fixed UMAP maps by unit PC scores, with one panel per component."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    output = Path(cfg.output)/'umap_first10'
    units = pd.read_csv(output/'neuron_coordinates.csv', float_precision='round_trip')
    if units.duplicated(['representation', 'recording_id', 'source_unit_row']).any():
        raise ValueError('Duplicate embedded units')
    limits = []
    for name, label in [('raw', 'Raw-Hz PCA'), ('scaled', 'Amplitude-scaled PCA')]:
        local = units.loc[units.representation.eq(name)].copy()
        order = np.random.default_rng(cfg.seed).permutation(len(local))
        fig, axes = plt.subplots(2, 5, figsize=(22, 9), layout='constrained', sharex=True, sharey=True)
        for component, ax in enumerate(axes.flat, 1):
            scores = local[f'PC{component}'].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite PC scores')
            low, high = np.percentile(scores, list(cfg.color_percentiles))
            if not low < 0 < high:
                raise ValueError('Expected score percentiles to bracket zero')
            points = ax.scatter(local.UMAP1.to_numpy()[order], local.UMAP2.to_numpy()[order],
                c=np.clip(scores[order], low, high), norm=TwoSlopeNorm(vmin=low, vcenter=0, vmax=high),
                cmap='RdBu_r', s=7, alpha=.9, linewidths=0)
            ax.set(title=f'PC{component}', xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal')
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
            bar = fig.colorbar(points, ax=ax, shrink=.75, fraction=.045, pad=.025, extend='both')
            bar.set_ticks([low, 0, high])
            bar.set_ticklabels([f'{low:.2g}', '0', f'{high:.2g}'])
            bar.ax.tick_params(labelsize=8)
            limits.append(dict(representation=name, pc=component, color_p05=low, color_p95=high))
        fig.suptitle(f'{label} · UMAP colored by PC score · {len(local):,} units', fontsize=18)
        fig.savefig(output/f'umap_pc_scores_{name}.png', dpi=180, facecolor='white')
        plt.close(fig)
        print(f'Saved {label}: ten PC-score panels', flush=True)
    pd.DataFrame(limits).to_csv(output/'pc_score_color_limits.csv', index=False)
