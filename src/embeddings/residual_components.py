"""Higher-dimensional UMAP and PCA of session-and-rate-corrected nuCLR means."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from umap import UMAP

from src.embeddings.session_residual_diagnostic import fit_effect, predicted_effect


def plot_components(frame, method, variance, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session_label': dict(zip(frame.session_label.drop_duplicates(), plt.get_cmap('tab20').colors)),
        'label': {'Unlabeled': '#C8CDD3', 'D1': '#2378B5', 'D2': '#E58928'},
    }
    fields = [('animal', 'Animal'), ('session_label', 'Session'), ('label', 'Cell type'),
              ('sampled_firing_rate_hz', 'Firing rate')]
    fig, axes = plt.subplots(4, 3, figsize=(18, 17))
    shuffled = frame.iloc[np.random.default_rng(0).permutation(len(frame))]
    for row, (field, title) in enumerate(fields):
        points = shuffled
        if field == 'label':
            points = pd.concat([shuffled[shuffled.label.eq('Unlabeled')], shuffled[shuffled.label.ne('Unlabeled')]])
        numeric = field == 'sampled_firing_rate_hz'
        norm = LogNorm(frame[field].min(), frame[field].max()) if numeric else None
        for column, (x, y) in enumerate([(1, 2), (3, 4), (5, 6)]):
            ax = axes[row, column]
            colors = points[field] if numeric else points[field].map(palettes[field])
            ax.scatter(points[f'{method}_{x}'], points[f'{method}_{y}'], c=colors, s=12, linewidths=0,
                       alpha=.85, **({'norm': norm, 'cmap': 'viridis'} if numeric else {}))
            x_label = f'UMAP {x}' if method == 'umap' else f'PC {x} ({variance[x-1]:.1%})'
            y_label = f'UMAP {y}' if method == 'umap' else f'PC {y} ({variance[y-1]:.1%})'
            ax.set(title=title, xlabel=x_label, ylabel=y_label, xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            if column == 2:
                if numeric:
                    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, fraction=.045, pad=.04)
                    ticks = [v for v in [1, 2, 5, 10, 20, 50, 100] if norm.vmin <= v <= norm.vmax]
                    bar.set_ticks(ticks, labels=[str(v) for v in ticks])
                    bar.minorticks_off()
                    bar.set_label('Observed Hz; log scale')
                else:
                    handles = [Line2D([], [], linestyle='', marker='o', color=color, markersize=5,
                                      label=f'{"Untagged" if label == "Unlabeled" else label} ({frame[field].eq(label).sum()})')
                               for label, color in palettes[field].items()]
                    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, fontsize=8)
    title = 'one UMAP fit with n_components = 6' if method == 'umap' else 'principal components 1–6'
    fig.suptitle(f'nuCLR · session + rate residuals · {title}', fontsize=20, weight='bold', y=.98)
    fig.text(.45, .953, f'{len(frame):,} CP/ACB neurons · rate-matched 10-epoch model · 20 s context · April 8 excluded',
             ha='center', fontsize=12)
    detail = ('Columns show dimensions 1–2, 3–4, and 5–6 of ONE 6D cosine UMAP: 15 neighbors, min_dist 0.1, seed 0.\n'
              'UMAP coordinates are not ranked by explained variance.' if method == 'umap' else
              f'Columns show PCs 1–2, 3–4, and 5–6 of ONE PCA. Centered 128D residuals; no coordinate standardization or unit normalization.\n'
              f'Axis percentages refer to remaining residual variance. First six PCs explain {variance[:6].sum():.1%} of residual variance.')
    fig.text(.055, .025, detail+'\nJoint OLS removes session indicators and a cubic spline of log10 firing rate (6 quantile knots). '
             'Session means are zero by construction; nonlinear structure may remain.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.055, right=.80, top=.91, bottom=.10, wspace=.28, hspace=.35)
    fig.savefig(output/f'{method}_six_components.png', dpi=160, facecolor='white')
    plt.close(fig)


def plot_variance(variance, output):
    import matplotlib.pyplot as plt
    cumulative = np.cumsum(variance)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pcs = np.arange(1, len(variance)+1)
    axes[0].bar(pcs[:20], variance[:20]*100, color=['#27877E']*6+['#9BBDB8']*14)
    axes[0].set(xlabel='Principal component', ylabel='Residual variance explained (%)',
                title='Individual components · first 20', xticks=[1, 2, 4, 6, 8, 10, 15, 20])
    axes[1].plot(pcs, cumulative*100, color='#27877E', linewidth=2)
    threshold_labels = []
    for threshold in [.5, .8, .9, .95]:
        count = int(np.searchsorted(cumulative, threshold)+1)
        axes[1].scatter(count, cumulative[count-1]*100, color='#365C99', s=20)
        threshold_labels.append(f'{threshold:.0%} variance: {count} '+('PC' if count == 1 else 'PCs'))
    axes[1].text(.40, .28, '\n'.join(threshold_labels), transform=axes[1].transAxes,
                 fontsize=11, linespacing=1.6, color='#365C99')
    axes[1].set(xlabel='Number of principal components', ylabel='Cumulative residual variance (%)',
                title='Cumulative variance · all 128 components', ylim=(0, 105), xlim=(1, 128))
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Session + rate residuals · PCA variance explained', fontsize=17, weight='bold')
    fig.text(.07, .04, f'Rate-matched nuCLR · 1,012 CP/ACB neurons · centered, unscaled 128D residuals.\n'
             f'First 2 PCs: {variance[:2].sum():.1%} · first 6: {variance[:6].sum():.1%} · first 10: {variance[:10].sum():.1%}. '
             'Percentages are of variance remaining after regression.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.07, right=.97, top=.82, bottom=.23, wspace=.28)
    fig.savefig(output/'pca_variance_explained.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(source, output):
    source, output = Path(source), Path(output)
    coordinates = pd.read_csv(source/'umap_coordinates.csv', dtype={'animal': str})
    frame = coordinates.query('model == "Rate-matched" and stage == "Session + rate"').reset_index(drop=True)
    keys = ['recording_id', 'source_unit_row']
    if len(frame) != 1012 or not pd.MultiIndex.from_frame(frame[keys]).is_unique:
        raise ValueError('Expected the same 1012 unique neurons from the joint correction')
    with np.load(source/'cache/residual_embeddings.npz') as saved:
        residual = saved['Rate-matched_Session + rate'].astype(float)
        raw = saved['Rate-matched_Raw'].astype(float)
    if residual.shape != (len(frame), 128) or not np.isfinite(residual).all():
        raise ValueError('Expected finite 128D residual embeddings')
    # Reproduce the saved joint fit to check the cache-to-metadata row correspondence.
    expected = raw-predicted_effect(frame, fit_effect(frame, raw, 'Session + rate'), raw.shape[1])
    np.testing.assert_allclose(expected, residual, atol=1e-10)
    output.mkdir(parents=True, exist_ok=False)
    print('Fitting one six-dimensional cosine UMAP on the saved joint residuals', flush=True)
    umap = UMAP(n_components=6, n_neighbors=15, min_dist=.1, metric='cosine', random_state=0,
                n_jobs=1).fit_transform(residual)
    print('Fitting centered, unscaled PCA with all 128 components', flush=True)
    pca = PCA(svd_solver='full').fit(residual)
    scores = pca.transform(residual)
    if not np.isfinite(umap).all() or not np.isfinite(scores).all():
        raise ValueError('Nonfinite reduction coordinates')
    np.testing.assert_allclose(pca.inverse_transform(scores), residual, atol=1e-10)
    frame = frame.drop(columns=[c for c in frame.columns if 'umap_' in c])
    new_coordinates = {**{f'umap_{i+1}': umap[:, i] for i in range(6)},
                       **{f'pc_{i+1}': scores[:, i] for i in range(scores.shape[1])}}
    frame = pd.concat([frame, pd.DataFrame(new_coordinates)], axis=1)
    frame.to_csv(output/'neuron_coordinates.csv', index=False)
    variance = pd.DataFrame(dict(pc=np.arange(1, 129), explained_variance=pca.explained_variance_,
                                explained_variance_fraction=pca.explained_variance_ratio_,
                                cumulative_variance_fraction=np.cumsum(pca.explained_variance_ratio_)))
    variance.to_csv(output/'pca_variance.csv', index=False)
    plot_components(frame, 'umap', pca.explained_variance_ratio_, output)
    plot_components(frame, 'pc', pca.explained_variance_ratio_, output)
    plot_variance(pca.explained_variance_ratio_, output)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\n'
        'Model: Rate-matched; stage: Session + rate. Same 1012 CP/ACB neuron means, April 8 excluded.\n'
        'Existing joint OLS residuals: session indicators + cubic spline of log10 sampled firing rate, 6 quantile knots.\n'
        'No regression changes, neuron filtering, model training, or new data.\n'
        'UMAP n_components=6, cosine, n_neighbors=15, min_dist=.1, random_state=0, n_jobs=1.\n'
        'PCA full SVD, mean-centered, no dimension scaling or vector normalization; all 128 PCs saved.\n'
        'Axes show pairs 1/2, 3/4, 5/6 from each single fit. UMAP dimensions are not variance-ranked.\n'
        'PCA variance percentages refer to the remaining residual variance, not the original embedding variance.\n'
        'Session and animal centroids coincide by construction. Nonlinear session/rate effects may remain.\n'
        'Training-cohort visualization; not evidence of unseen-session generalization.\n')
    print(variance.head(10).to_string(index=False), flush=True)
    print(f'Saved figures: {output}', flush=True)
