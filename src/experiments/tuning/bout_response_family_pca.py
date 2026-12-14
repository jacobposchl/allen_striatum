"""Describe continuous variation of normalized trial-family response averages."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.experiments.tuning.bout_response_maps import load_responses


def run(cfg):
    points, _, normalized = load_responses(cfg)
    response_cfg = OmegaConf.load(resolve(cfg.response_config))
    with np.load(resolve(response_cfg.output) / 'cache/bout_onset_trial_psth.npz') as cached:
        times = cached['offsets_s']
    assert normalized.shape[1] == len(times)
    fit_families(cfg, points, normalized, times)


def run_onset_offset(cfg):
    """Use the exact concatenated vectors from the preceding similarity matrices."""
    output = resolve(cfg.output)
    points = pd.read_csv(output / 'response_metadata.csv')
    with np.load(output / 'cache/onset_offset_response_vectors.npz') as cached:
        normalized = cached['normalized']
        times, offset_times = cached['onset_times_s'], cached['offset_times_s']
        np.testing.assert_array_equal(cached['unit_id'], points.unit_id)
        np.testing.assert_array_equal(cached['condition'], points.condition)
        weighted = np.concatenate([
            cached['onset_delta_hz'] / np.sqrt(len(times)),
            cached['offset_delta_hz'] / np.sqrt(len(offset_times)),
        ], axis=1)
    np.testing.assert_allclose(normalized, weighted / np.linalg.norm(weighted, axis=1, keepdims=True))
    np.testing.assert_allclose(np.linalg.norm(normalized, axis=1), 1)
    assert normalized.shape == (len(points), len(times) + len(offset_times))
    assert np.isfinite(normalized).all()
    fit_families(cfg, points, normalized, times, offset_times)


def fit_families(cfg, points, normalized, times, offset_times=None):
    """Fit each family separately and summarize its leading PCs with rank quintiles."""
    families = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
    results = []
    all_means = []
    variance_rows = []
    curve_rows = []
    for family in families:
        selected = points.condition.eq(family).to_numpy()
        metadata = points.loc[selected].reset_index(drop=True)
        curves = normalized[selected]
        assert metadata.unit_id.is_unique
        with threadpool_limits(limits=int(cfg.cpu_threads)):
            pca = PCA(svd_solver='full')
            scores = pca.fit_transform(curves)
        np.testing.assert_allclose(pca.inverse_transform(scores), curves, atol=1e-12)
        groups = []
        table = metadata.copy()
        for component in range(4):
            table[f'pc{component + 1}'] = scores[:, component]
        for component in range(2):
            # Rank quintiles give five nearly equal groups; these are not clusters.
            order = np.argsort(scores[:, component], kind='stable')
            members = np.array_split(order, 5)
            np.testing.assert_array_equal(np.sort(np.concatenate(members)), np.arange(len(curves)))
            labels = np.empty(len(curves), dtype=int)
            means = []
            for group, indices in enumerate(members, start=1):
                labels[indices] = group
                mean = curves[indices].mean(axis=0)
                means.append(mean)
                blocks = [('onset', times, mean[:len(times)])]
                if offset_times is not None:
                    blocks.append(('offset', offset_times, mean[len(times):]))
                for alignment, block_times, block_mean in blocks:
                    curve_rows.extend(dict(condition=family, component=component + 1,
                                           score_group=group, n_neurons=len(indices),
                                           alignment=alignment, time_s=t, mean_normalized_delta_fr=y)
                                      for t, y in zip(block_times, block_mean))
            table[f'pc{component + 1}_score_group'] = labels
            groups.append((np.array(means), [len(indices) for indices in members]))
            all_means.extend(means)
        output = resolve(cfg.output) / 'by_condition' / family
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / 'normalized_pca_coordinates.csv', index=False)
        variance_rows.extend(dict(condition=family, component=i + 1,
                                  explained_variance_ratio=value)
                             for i, value in enumerate(pca.explained_variance_ratio_))
        results.append((family, metadata, scores, pca.explained_variance_ratio_, groups, output))

    low, high = np.min(all_means), np.max(all_means)
    padding = .08 * (high - low)
    for family, metadata, scores, variance, groups, output in results:
        plot_family(family, metadata, scores, variance, groups, times,
                    (low - padding, high + padding), output, offset_times)
        print(f'{family}: N={len(metadata)}; PC1–2={variance[:2].sum():.1%}; '
              f'PC1–4={variance[:4].sum():.1%}', flush=True)
    pd.DataFrame(variance_rows).to_csv(resolve(cfg.output) / 'by_condition/pca_explained_variance.csv', index=False)
    pd.DataFrame(curve_rows).to_csv(resolve(cfg.output) / 'by_condition/pca_score_group_mean_shapes.csv', index=False)


def plot_family(family, metadata, scores, variance, groups, times, limits, output, offset_times=None):
    paired = offset_times is not None
    fig = plt.figure(figsize=(17, 12 if paired else 9))
    grid = fig.add_gridspec(3 if paired else 2, 4, height_ratios=[1, 1.05, 1.05] if paired else [1, 1.2],
                           left=.065, right=.98, bottom=.09, top=.86,
                           wspace=.38, hspace=.52 if paired else .48)
    palettes = {
        'region': [('CP', 'CP', '#c99419'), ('ACB', 'ACB', '#334b62')],
        'cell_type': [('Unlabeled', 'Untagged', '#bdbdbd'),
                      ('D1', 'D1', '#7b3294'), ('D2', 'D2', '#008837')],
    }
    for column in range(4):
        first_pc = 0 if column < 2 else 2
        annotation = 'region' if column % 2 == 0 else 'cell_type'
        ax = fig.add_subplot(grid[0, column])
        for value, label, color in palettes[annotation]:
            selected = metadata[annotation].eq(value).to_numpy()
            ax.scatter(scores[selected, first_pc], scores[selected, first_pc + 1],
                       color=color, label=label, s=27, alpha=.85, edgecolors='none')
        # Identical limits for the two colorings of each component pair.
        for dim, set_lim in [(first_pc, ax.set_xlim), (first_pc + 1, ax.set_ylim)]:
            lo, hi = scores[:, dim].min(), scores[:, dim].max()
            pad = .08 * (hi - lo)
            set_lim(lo - pad, hi + pad)
        ax.set_xlabel(f'PC{first_pc + 1} ({variance[first_pc]:.1%})')
        ax.set_ylabel(f'PC{first_pc + 2} ({variance[first_pc + 1]:.1%})')
        ax.set_title('Anatomical region' if annotation == 'region' else 'Cell type', fontsize=13)
        ax.legend(fontsize=8, loc='best', framealpha=.85)
        ax.spines[['top', 'right']].set_visible(False)

    colors = plt.get_cmap('viridis')(np.linspace(.05, .9, 5))
    for component, (means, counts) in enumerate(groups):
        blocks = [('onset', times, means[:, :len(times)])]
        if paired:
            blocks.append(('offset', offset_times, means[:, len(times):]))
        for alignment, (name, block_times, block_means) in enumerate(blocks):
            column = alignment if paired else component
            ax = fig.add_subplot(grid[component + 1 if paired else 1, column * 2:column * 2 + 2])
            for group, (mean, count, color) in enumerate(zip(block_means, counts, colors), start=1):
                qualifier = ' · lowest' if group == 1 else ' · highest' if group == 5 else ''
                ax.plot(block_times, mean, color=color, lw=1.8,
                        label=f'Q{group}{qualifier} (n={count})')
            ax.axhline(0, color='#999999', lw=.7, zorder=0)
            ax.axvline(0, color='#555555', lw=1, ls='--', zorder=0)
            half_bin = np.diff(block_times).mean() / 2
            ax.set(xlim=(block_times[0]-half_bin, block_times[-1]+half_bin), ylim=limits,
                   xlabel=f'Time from licking-bout {name} (s)',
                   ylabel='Normalized response' if paired else 'Normalized Δ firing rate',
                   title=f'PC{component + 1}: low → high scores · {name}-aligned response')
            ax.legend(fontsize=8, loc='upper right', framealpha=.9)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · ' + family.replace('_', ' · ').title(), fontsize=23, y=.98)
    representation = 'normalized onset + offset responses' if paired else 'normalized baseline-subtracted responses'
    fig.text(.5, .935 if paired else .925, f'{len(metadata)} neurons · PCA of {representation}',
             ha='center', fontsize=13)
    description = 'Curves: means within five approximately equal PC-score groups (Q1–Q5); groups are not clusters.'
    if paired:
        description += '\nSame neurons in paired onset/offset panels; window-length weighting and one joint normalization. No smoothing.'
    fig.text(.5, .025, description, ha='center', fontsize=11)
    path = output / ('normalized_onset_offset_pca_gradients.png' if paired else 'normalized_response_pca_gradients.png')
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f'Saved {path}', flush=True)
