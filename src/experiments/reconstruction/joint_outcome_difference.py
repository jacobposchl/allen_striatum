"""Project reward-minus-omission differences of per-neuron joint latent means."""
from pathlib import Path

import numpy as np
import pandas as pd
from umap import UMAP


def plot_difference(frame, output, variance_ratio=None, region=None, reference_frame=None, rate_filter_note=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm
    from matplotlib.lines import Line2D

    is_pca = variance_ratio is not None
    reference = frame if reference_frame is None else reference_frame
    projection = 'PCA' if is_pca else 'UMAP'
    x_field, y_field = ('pc_1', 'pc_2') if is_pca else ('umap_1', 'umap_2')
    axis_labels = ([f'PC{i+1} ({ratio:.1%} variance)' for i, ratio in enumerate(variance_ratio[:2])]
                   if is_pca else ['UMAP 1', 'UMAP 2'])
    palettes = {
        'animal': dict(zip(sorted(reference.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session': dict(zip(sorted(reference.session.unique()), plt.get_cmap('tab20').colors)),
        'cell_type': {'D1': '#8E44AD', 'D2': '#15976E', 'Untagged': '#BFC4CA'},
        'region': {'CP': '#C99712', 'ACB': '#344E66'},
    }
    fields = [('animal', 'Animal'), ('session', 'Session'), ('cell_type', 'Cell type'),
              ('region', 'Striatal region'), ('mean_rate_hz', 'Mean neuron firing rate'),
              ('rate_difference_hz', 'Firing rate: reward − omission')]
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    order = np.random.default_rng(17).permutation(len(frame))
    points = frame.iloc[order]
    for ax, (field, title) in zip(axes.flat, fields):
        if field in palettes:
            ax.scatter(points[x_field], points[y_field], c=points[field].map(palettes[field]),
                       s=16, alpha=.85, linewidths=0)
            handles = [Line2D([], [], linestyle='', marker='o', color=color, markersize=5,
                              label=f'{label} ({frame[field].eq(label).sum():,})')
                       for label, color in palettes[field].items()
                       if frame[field].eq(label).any() or field == 'cell_type']
            ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
        else:
            if field == 'mean_rate_hz':
                colors, cmap = np.log1p(points[field]), 'viridis'
                norm = Normalize(0, max(float(np.log1p(reference[field]).max()), 1e-8))
            else:
                colors, cmap = points[field], 'RdBu_r'
                limit = max(float(reference[field].abs().max()), 1e-8)
                norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
            ax.scatter(points[x_field], points[y_field], c=colors, cmap=cmap, norm=norm,
                       s=16, alpha=.85, linewidths=0)
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=.045, pad=.03)
            if field == 'mean_rate_hz':
                ticks = np.array([0, 1, 3, 10, 30, 100])
                ticks = ticks[ticks <= reference[field].max()]
                bar.set_ticks(np.log1p(ticks), labels=[str(t) for t in ticks])
                bar.set_label('Hz; log color scale')
            else:
                bar.set_label('Δ Hz; positive = higher on reward trials')
        ax.set(title=title, xlabel=axis_labels[0], ylabel=axis_labels[1])
        if not is_pca:
            ax.set(xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    title = 'Joint latent difference · reward − omission'
    if region is not None:
        title = f'{region} only · {title}'
    if rate_filter_note is not None:
        title += ' · firing rate P5–P95'
    fig.suptitle(title, fontsize=22, weight='bold', y=.98)
    fig.text(.5, .94, f'{len(frame):,} neurons · {frame.session.nunique()} sessions · '
             f'{frame.animal.nunique()} animals · one vector per neuron · same {projection} in every panel',
             ha='center', fontsize=13)
    method_note = (f'PCA: centered 256D difference vectors; no feature scaling, unit normalization, or whitening. PC1 + PC2 explain {sum(variance_ratio[:2]):.1%} of variance.'
                   if is_pca else 'UMAP: cosine distance, 30 neighbors, min_dist 0.15, seed 17, no PCA. Cosine emphasizes vector direction rather than magnitude.')
    region_note = (f'\nUMAP fitted independently to {region} neurons; coordinates are not shared across regions. Colors and firing-rate scales match between CP and ACB.'
                   if region is not None else '')
    if rate_filter_note is not None:
        region_note += f'\n{rate_filter_note}'
    fig.text(.045, .025,
             f'Subtract the omission mean from the reward mean in the original 256D space, before {projection}. All eligible trials contribute; choices pooled.\n'
             f'{method_note}\n'
             'Rates: observed spikes in the −0.5 to +3 s bout-aligned window. Mean rate weights outcomes by their trial counts.' + region_note,
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.045, right=.9, top=.88, bottom=.14, hspace=.28, wspace=.55)
    fig.savefig(output/f'joint_outcome_difference_{projection.lower()}.png', dpi=180, facecolor='white')
    plt.close(fig)


def run_rate_filtered(source):
    root = Path(source)/'joint_outcome_difference'
    frame = pd.read_csv(root/'joint_outcome_difference_coordinates.csv', dtype={'session': str, 'animal': str})
    with np.load(root/'joint_outcome_difference_latents.npz') as arrays:
        values = arrays['embeddings'].copy()
        for field in ['session', 'unit_id']:
            np.testing.assert_array_equal(arrays[field], frame[field].to_numpy())
    rates = frame.mean_rate_hz.to_numpy()
    if values.shape != (len(frame), 256) or not np.isfinite(values).all() or not np.isfinite(rates).all():
        raise ValueError('Expected finite 256D vectors and mean firing rates')
    lower, upper = np.quantile(rates, [.05, .95])
    selected = (rates >= lower) & (rates <= upper)
    subset = frame.loc[selected].copy()
    if len(subset) <= 30 or not (np.linalg.norm(values[selected], axis=1) > 0).all():
        raise ValueError('Need more than 30 finite nonzero vectors for UMAP')
    print(f'Global mean firing-rate P5–P95: {lower:.6f}–{upper:.6f} Hz; '
          f'keeping {len(subset)}/{len(frame)} neurons. {subset.cell_type.value_counts().to_dict()}; '
          f'{subset.region.value_counts().to_dict()}', flush=True)
    xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', random_state=17, n_jobs=1).fit_transform(values[selected])
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite filtered UMAP coordinates')
    subset['umap_1'], subset['umap_2'] = xy.T
    output = root/'firing_rate_p05_p95'
    output.mkdir(exist_ok=False)
    subset.to_csv(output/'joint_outcome_difference_coordinates.csv', index=False)
    frame[['session', 'unit_id', 'cell_type', 'region', 'mean_rate_hz']].assign(
        included=selected, lower_hz=lower, upper_hz=upper).to_csv(output/'firing_rate_selection.csv', index=False)
    plot_difference(subset, output, reference_frame=frame,
                    rate_filter_note=f'Combined CP + ACB: retain mean firing rate {lower:.3f}–{upper:.3f} Hz '
                    f'(global P5–P95); refit UMAP on these {len(subset)} neurons only.')
    print(f'Saved: {output}/joint_outcome_difference_umap.png', flush=True)


def run_regions(source):
    root = Path(source)/'joint_outcome_difference'
    frame = pd.read_csv(root/'joint_outcome_difference_coordinates.csv', dtype={'session': str, 'animal': str})
    with np.load(root/'joint_outcome_difference_latents.npz') as arrays:
        values = arrays['embeddings'].copy()
        for field in ['session', 'unit_id']:
            np.testing.assert_array_equal(arrays[field], frame[field].to_numpy())
    if values.shape != (len(frame), 256) or not np.isfinite(values).all() or not (np.linalg.norm(values, axis=1) > 0).all():
        raise ValueError('Expected aligned, finite, nonzero 256D difference vectors')
    if not frame.region.isin(['CP', 'ACB']).all() or frame.duplicated(['session', 'unit_id']).any():
        raise ValueError('Expected unique neurons with CP/ACB anatomy')
    output = root/'by_region'
    output.mkdir(exist_ok=False)
    for region in ['CP', 'ACB']:
        selected = frame.region.eq(region).to_numpy()
        subset = frame.loc[selected].copy()
        if len(subset) <= 30:
            raise ValueError('Need more than 30 neurons for the existing UMAP settings')
        print(f'{region}: fitting UMAP to {len(subset)} neurons; {subset.cell_type.value_counts().to_dict()}', flush=True)
        xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', random_state=17, n_jobs=1).fit_transform(values[selected])
        if not np.isfinite(xy).all():
            raise ValueError('Nonfinite regional UMAP coordinates')
        subset['umap_1'], subset['umap_2'] = xy.T
        region_output = output/region
        region_output.mkdir()
        subset.to_csv(region_output/'joint_outcome_difference_coordinates.csv', index=False)
        plot_difference(subset, region_output, region=region, reference_frame=frame)
    print(f'Saved independent CP and ACB maps: {output}', flush=True)


def run_pca(source):
    from sklearn.decomposition import PCA

    output = Path(source)/'joint_outcome_difference'
    frame = pd.read_csv(output/'joint_outcome_difference_coordinates.csv', dtype={'session': str, 'animal': str})
    with np.load(output/'joint_outcome_difference_latents.npz') as arrays:
        values = arrays['embeddings'].astype(np.float64)
        for field in ['session', 'unit_id']:
            np.testing.assert_array_equal(arrays[field], frame[field].to_numpy())
    if values.shape != (len(frame), 256) or not np.isfinite(values).all():
        raise ValueError('Expected finite 256D difference vectors aligned to metadata')
    pca = PCA(svd_solver='full')
    scores = pca.fit_transform(values)
    np.testing.assert_allclose(pca.inverse_transform(scores), values, atol=1e-10)
    np.testing.assert_allclose(scores.var(axis=0, ddof=1), pca.explained_variance_, atol=1e-10)
    frame = frame.drop(columns=['umap_1', 'umap_2'])
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite PCA coordinates')
    coordinates = pd.DataFrame(scores, columns=[f'pc_{i+1}' for i in range(scores.shape[1])])
    frame = pd.concat([frame, coordinates], axis=1)
    frame.to_csv(output/'joint_outcome_difference_pca_coordinates.csv', index=False)
    pd.DataFrame({'pc': np.arange(1, len(pca.explained_variance_ratio_)+1),
                  'variance_explained': pca.explained_variance_ratio_,
                  'cumulative_variance_explained': pca.explained_variance_ratio_.cumsum()}).to_csv(
                      output/'joint_outcome_difference_pca_variance.csv', index=False)
    plot_difference(frame, output, variance_ratio=pca.explained_variance_ratio_)
    print(f'PCA: {len(frame):,} neurons; PC1={pca.explained_variance_ratio_[0]:.2%}, '
          f'PC2={pca.explained_variance_ratio_[1]:.2%}; validated full reconstruction and score variances.', flush=True)
    print(f'Saved: {output}/joint_outcome_difference_pca.png', flush=True)


def run(source):
    source = Path(source)
    averages = source/'joint_outcome_averages'
    frame = pd.read_csv(averages/'joint_outcome_umap_coordinates.csv', dtype={'session': str, 'animal': str})
    with np.load(averages/'joint_outcome_latents.npz') as arrays:
        values = arrays['embeddings'].copy()
        for field in ['session', 'unit_id', 'outcome']:
            np.testing.assert_array_equal(arrays[field], frame[field].to_numpy())
    if values.shape != (len(frame), 256) or not frame.outcome.isin(['Reward', 'Omission']).all():
        raise ValueError('Expected 256D joint outcome means')
    frame['vector_row'] = np.arange(len(frame))
    keys = ['session', 'unit_id']
    reward = frame[frame.outcome.eq('Reward')]
    omission = frame[frame.outcome.eq('Omission')]
    pairs = reward.merge(omission, on=keys, suffixes=('_reward', '_omission'), validate='one_to_one', how='outer', indicator=True)
    if not pairs['_merge'].eq('both').all():
        raise ValueError('Every neuron must have both outcomes')
    for field in ['animal', 'source_unit_row', 'cell_type']:
        np.testing.assert_array_equal(pairs[f'{field}_reward'], pairs[f'{field}_omission'])
    differences = values[pairs.vector_row_reward.to_numpy()] - values[pairs.vector_row_omission.to_numpy()]
    norms = np.linalg.norm(differences, axis=1)
    if not np.isfinite(differences).all() or not (norms > 0).all():
        raise ValueError('Cosine UMAP requires finite nonzero difference vectors')
    result = pairs[keys].copy()
    for field in ['animal', 'source_unit_row', 'cell_type']:
        result[field] = pairs[f'{field}_reward']
    for outcome in ['reward', 'omission']:
        result[f'{outcome}_trials'] = pairs[f'trials_{outcome}']
        result[f'{outcome}_rate_hz'] = pairs[f'neuron_rate_hz_{outcome}']
    result['mean_rate_hz'] = (result.reward_rate_hz*result.reward_trials + result.omission_rate_hz*result.omission_trials)/(result.reward_trials+result.omission_trials)
    result['rate_difference_hz'] = result.reward_rate_hz-result.omission_rate_hz
    result['difference_norm'] = norms
    anatomy = []
    for session in result.session.unique():
        units = pd.read_csv(source/'recordings'/session/'units.csv')
        anatomy.append(units[['id', 'source_unit_row', 'ccf_acronym']].assign(session=session))
    anatomy = pd.concat(anatomy).rename(columns={'id': 'unit_id', 'ccf_acronym': 'region'})
    result = result.merge(anatomy, on=keys+['source_unit_row'], how='left', validate='one_to_one', sort=False)
    np.testing.assert_array_equal(result[keys].to_numpy(), pairs[keys].to_numpy())
    if not result.region.isin(['CP', 'ACB']).all():
        raise ValueError('Missing or unexpected anatomical labels')
    print(f'Projecting {len(result):,} reward-minus-omission vectors; regions: {result.region.value_counts().to_dict()}', flush=True)
    xy = UMAP(n_neighbors=30, min_dist=.15, metric='cosine', random_state=17, n_jobs=1).fit_transform(differences)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite UMAP coordinates')
    result['umap_1'], result['umap_2'] = xy.T
    output = source/'joint_outcome_difference'
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'joint_outcome_difference_latents.npz', embeddings=differences,
                        session=result.session.to_numpy(str), unit_id=result.unit_id.to_numpy())
    result.to_csv(output/'joint_outcome_difference_coordinates.csv', index=False)
    plot_difference(result, output)
    print(f'Completed: {output}', flush=True)
