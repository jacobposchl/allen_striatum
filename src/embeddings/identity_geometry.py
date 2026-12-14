"""Firing-rate views and Ward-ordered cosine distances for saved neuron embeddings."""
from pathlib import Path

import numpy as np
import pandas as pd


def run(folder, rate_regressed=False, all_sessions=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, to_rgba
    from matplotlib.lines import Line2D
    from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
    from scipy.spatial.distance import pdist, squareform

    folder = Path(folder)
    if rate_regressed and all_sessions:
        raise ValueError('All-session plotting requires the original embeddings')
    if rate_regressed:
        folder = folder / 'log_rate_regressed'
        frame = pd.read_csv(folder / 'unit_coordinates.csv')
        with np.load(folder / 'regression.npz') as saved:
            values = saved['residual_embeddings'].astype(np.float64)
        if len(values) != len(frame):
            raise ValueError('Residual embeddings do not match saved metadata')
        title_prefix = 'Rate-regressed nuCLR'
        embedding_description = '128-dimensional residual embeddings'
        coordinate_prefix = 'residual'
    else:
        coordinate_file = 'umap_coordinates.csv' if all_sessions else 'umap_coordinates_excluding_2025-04-08.csv'
        frame = pd.read_csv(folder / coordinate_file, dtype={'animal': str})
        metadata = pd.read_csv(folder / 'unit_metadata.csv')
        keys = ['recording_id', 'source_unit_row']
        source_index = pd.MultiIndex.from_frame(metadata[keys])
        selected_index = pd.MultiIndex.from_frame(frame[keys])
        if not source_index.is_unique or not selected_index.is_unique:
            raise ValueError('Neuron identifiers must be unique')
        rows = source_index.get_indexer(selected_index)
        if (rows < 0).any():
            raise ValueError('Plotted units must match saved embedding metadata')
        with np.load(folder / 'neuron_embeddings.npz') as saved:
            values = saved['trained'][rows].astype(np.float64)
        title_prefix = 'CP/ACB-only nuCLR'
        embedding_description = 'original 128-dimensional embeddings'
        coordinate_prefix = 'trained'
    scope = f'All {frame.recording_id.nunique()} sessions' if all_sessions else 'April 8 excluded'
    output = folder / 'ward_all_sessions' if all_sessions else folder
    if all_sessions:
        output.mkdir(exist_ok=False)
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(values).all() or (norms == 0).any():
        raise ValueError('Cosine geometry requires finite, nonzero embeddings')
    normalized = values / norms[:, None]
    distances = squareform(pdist(normalized, metric='cosine'))
    np.clip(distances, 0, 2, out=distances)
    # Ward operates on observations in Euclidean space, never cosine distances.
    tree = linkage(normalized, method='ward', metric='euclidean', optimal_ordering=True)
    order = leaves_list(tree)
    ordered = frame.iloc[order].copy()
    ordered.insert(0, 'ward_order', np.arange(len(frame)))
    ordered.to_csv(output / 'ward_ordered_units.csv', index=False)
    np.save(output / 'ward_ordered_cosine_distances.npy', distances[np.ix_(order, order)].astype(np.float32))
    pd.DataFrame(tree, columns=['left_child', 'right_child', 'ward_height', 'n_units']).to_csv(
        output / 'ward_linkage.csv', index=False)

    xy = frame[[coordinate_prefix+'_umap_1', coordinate_prefix+'_umap_2']].to_numpy()
    rates = frame.sampled_firing_rate_hz.to_numpy()
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError('This logarithmic rate plot requires positive finite rates')
    rate_norm = LogNorm(vmin=rates.min(), vmax=rates.max())
    if not all_sessions:
        draw_order = np.random.default_rng(0).permutation(len(frame))
        fig, ax = plt.subplots(figsize=(10, 8))
        points = ax.scatter(*xy[draw_order].T, c=rates[draw_order], norm=rate_norm,
                            cmap='viridis', s=20, alpha=.9, linewidths=0)
        colorbar = fig.colorbar(points, ax=ax, fraction=.045, pad=.035)
        colorbar.set_label('Mean firing rate (Hz; logarithmic color scale)')
        ticks = [v for v in [1, 2, 5, 10, 20, 50, 100] if rates.min() <= v <= rates.max()]
        colorbar.set_ticks(ticks, labels=[str(v) for v in ticks])
        colorbar.minorticks_off()
        ax.set(xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
        ax.spines[['top', 'right']].set_visible(False)
        fig.suptitle(f'{title_prefix} · firing rate', fontsize=19, weight='bold', y=.97)
        fig.text(.5, .925, f'{len(frame):,} units · same UMAP coordinates · {scope}', ha='center', fontsize=12)
        fig.text(.08, .035, 'Mean rate across sampled 20 s behavior windows, including zero-spike windows.\n20 s context · 50% dropout · 10 training epochs.', fontsize=10, color='#526171')
        fig.subplots_adjust(left=.08, right=.88, bottom=.13, top=.88)
        fig.savefig(output / 'trained_firing_rate_excluding_2025-04-08.png', dpi=180, facecolor='white')
        plt.close(fig)

    cell_colors = {'D1': '#2378B5', 'D2': '#E58928', 'Unlabeled': '#C8CDD3'}
    region_colors = {'CP': '#1f77b4', 'ACB': '#aec7e8'}
    bands = [('label', cell_colors, 'Cell type'), ('ccf_acronym', region_colors, 'Region')]
    if all_sessions:
        animal_colors = dict(zip(sorted(frame.animal.unique()), plt.get_cmap('tab10').colors))
        session_colors = dict(zip(sorted(frame.recording_id.unique()), plt.get_cmap('tab20').colors))
        bands.extend([('animal', animal_colors, 'Animal'), ('recording_id', session_colors, 'Session')])
    fig = plt.figure(figsize=(15, 14) if all_sessions else (14, 13))
    grid = fig.add_gridspec(len(bands)+3, 2, height_ratios=[1.6, *([.18]*len(bands)), .18, 8],
                           width_ratios=[1, .055], left=.10, right=.82, bottom=.09,
                           top=.89, hspace=.07, wspace=.08)
    ax_tree = fig.add_subplot(grid[0, 0])
    rendered = dendrogram(tree, ax=ax_tree, no_labels=True, color_threshold=0,
                          above_threshold_color='#526171')
    assert np.array_equal(rendered['leaves'], order)
    ax_tree.set_ylabel('Ward merge height')
    ax_tree.set_xticks([])
    ax_tree.spines[['top', 'right', 'bottom']].set_visible(False)
    for row, (field, palette, label) in enumerate(bands, 1):
        ax = fig.add_subplot(grid[row, 0])
        rgba = np.array([to_rgba(palette[v]) for v in ordered[field]])
        ax.imshow(rgba[None], aspect='auto', interpolation='nearest')
        ax.set(xticks=[], yticks=[])
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    ax_rate = fig.add_subplot(grid[len(bands)+1, 0])
    ax_rate.imshow(rates[order][None], cmap='viridis', norm=rate_norm, aspect='auto', interpolation='nearest')
    ax_rate.set(xticks=[], yticks=[])
    ax_rate.set_ylabel('Rate', rotation=0, ha='right', va='center', fontsize=9)
    for spine in ax_rate.spines.values():
        spine.set_visible(False)
    ax = fig.add_subplot(grid[len(bands)+2, 0])
    matrix = ax.imshow(distances[np.ix_(order, order)], cmap='magma', vmin=0,
                       vmax=float(distances.max()) if all_sessions else (2.0 if rate_regressed else 1.5),
                       interpolation='nearest', aspect='auto')
    positions = [0, 249, 499, 749, len(frame)-1]
    labels = [str(i+1) for i in positions]
    ax.set_xticks(positions, labels=labels)
    ax.set_yticks(positions, labels=labels)
    ax.set(xlabel='Neuron (Ward leaf order)', ylabel='Neuron (same Ward leaf order)')
    cax = fig.add_subplot(grid[len(bands)+2, 1])
    fig.colorbar(matrix, cax=cax, label='Cosine distance · 0 = most similar')
    handles = [Line2D([], [], marker='s', linestyle='', color=color, markersize=7,
                      label='Untagged' if name == 'Unlabeled' else name)
               for name, color in {**cell_colors, **region_colors}.items()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.84, .91), frameon=False)
    if all_sessions:
        animal_handles = [Line2D([], [], marker='s', linestyle='', color=color, markersize=6, label=label)
                          for label, color in animal_colors.items()]
        session_labels = frame.drop_duplicates('recording_id').set_index('recording_id').session_label
        session_handles = [Line2D([], [], marker='s', linestyle='', color=color, markersize=6,
                                  label=session_labels.loc[label]) for label, color in session_colors.items()]
        fig.legend(handles=animal_handles, loc='upper left', bbox_to_anchor=(.84, .78), frameon=False, title='Animal', fontsize=9)
        fig.legend(handles=session_handles, loc='upper left', bbox_to_anchor=(.84, .65), frameon=False, title='Session', fontsize=8)
    rate_ax = fig.add_axes([.86, .29 if all_sessions else .70, .025, .075])
    rate_bar = fig.colorbar(plt.cm.ScalarMappable(norm=rate_norm, cmap='viridis'), cax=rate_ax)
    rate_bar.set_ticks([2, 10, 50], labels=['2', '10', '50'])
    rate_bar.minorticks_off()
    rate_bar.set_label('Rate (Hz; log)', fontsize=9)
    rate_ax.tick_params(labelsize=8)
    fig.suptitle(f'{title_prefix} · epoch 10 · Ward clustering', fontsize=18, weight='bold', y=.975)
    fig.text(.5, .94, f'{len(frame):,} neurons · {embedding_description} · {scope}', ha='center', fontsize=12)
    fig.text(.10, .025, 'Ward clustering uses Euclidean distances on L2-normalized embeddings (squared Euclidean = 2 × cosine distance).\nHeatmap shows cosine distance; identical neuron ordering on both axes. No fixed cluster count imposed.', fontsize=10, color='#526171')
    filename = 'epoch_0010_ward_cosine_distances.png' if all_sessions else 'trained_cosine_distance_ward_excluding_2025-04-08.png'
    fig.savefig(output / filename, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Saved Ward dendrogram, cosine-distance matrix and neuron ordering: {output}')
    print(f'Cosine distance range: {distances.min():.4f}–{distances.max():.4f}')
