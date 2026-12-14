"""Matched-neuron comparison of original nuCLR and firing-rate interventions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from umap import UMAP


def run(baseline, compressed):
    baseline, compressed = Path(baseline), Path(compressed)
    old_meta = pd.read_csv(baseline/'unit_metadata.csv', dtype={'animal': str})
    new_meta = pd.read_csv(compressed/'unit_metadata.csv', dtype={'animal': str})
    pd.testing.assert_frame_equal(old_meta, new_meta[old_meta.columns])
    pd.testing.assert_frame_equal(pd.read_csv(baseline/'sampled_windows.csv'), pd.read_csv(compressed/'sampled_windows.csv'))
    old_provenance = json.loads((baseline/'provenance.json').read_text())
    new_provenance = json.loads((compressed/'provenance.json').read_text())
    rate_matched = new_provenance.get('contrastive_loss', {}).get('negative_rate_bandwidth') is not None
    variant = 'Rate-matched' if rate_matched else 'Compressed'
    for field in ['data_fingerprint', 'selection', 'analysis', 'pooling']:
        if old_provenance[field] != new_provenance[field]:
            raise ValueError(f'Baseline and compressed analyses differ in {field}')
    frame = pd.read_csv(baseline/'umap_coordinates_excluding_2025-04-08.csv', dtype={'animal': str})
    index = pd.MultiIndex.from_frame(old_meta[['recording_id', 'source_unit_row']])
    rows = index.get_indexer(pd.MultiIndex.from_frame(frame[['recording_id', 'source_unit_row']]))
    if not index.is_unique or (rows < 0).any():
        raise ValueError('Invalid matched neuron identities')
    output = compressed/'rate_comparison'
    output.mkdir(exist_ok=False)
    log_rate = np.log10(frame.sampled_firing_rate_hz.to_numpy())
    bins = pd.qcut(frame.sampled_firing_rate_hz, 5, labels=False).to_numpy()
    chance = np.mean((np.bincount(bins)[bins]-1)/(len(bins)-1))
    records, pcs, predictions = [], [], frame[['recording_id', 'source_unit_row']].copy()
    trained = {}
    for name, folder in [('Original', baseline), (variant, compressed)]:
        with np.load(folder/'neuron_embeddings.npz') as saved:
            embeddings = {stage: saved[stage][rows].astype(np.float64) for stage in ['initial', 'trained']}
        trained[name] = embeddings['trained']
        for stage, values in embeddings.items():
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite embeddings')
            distance = pairwise_distances(values, metric='cosine')
            np.fill_diagonal(distance, np.inf)
            neighbors = np.argsort(distance, axis=1)[:, :15]
            same_bin = float((bins[neighbors] == bins[:, None]).mean())
            predicted = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10)), values, log_rate,
                                          groups=frame.recording_id, cv=GroupKFold(n_splits=5), n_jobs=1)
            predictions[f'{name.lower()}_{stage}_predicted_log10_hz'] = predicted
            pca = PCA(svd_solver='full').fit(values)
            scores = pca.transform(values)
            records.append(dict(model=name, stage=stage, rate_bin_neighbor_fraction=same_bin,
                                random_rate_bin_fraction=chance, excess_rate_bin_fraction=same_bin-chance,
                                log_rate_group_cv_r2=r2_score(log_rate, predicted),
                                same_session_neighbor_fraction=float((frame.recording_id.to_numpy()[neighbors] == frame.recording_id.to_numpy()[:, None]).mean()),
                                same_animal_neighbor_fraction=float((frame.animal.to_numpy()[neighbors] == frame.animal.to_numpy()[:, None]).mean()),
                                centered_embedding_total_variance=float(pca.explained_variance_.sum())))
            for pc in range(4):
                pcs.append(dict(model=name, stage=stage, pc=pc+1, variance_explained=pca.explained_variance_ratio_[pc],
                                pearson_log_rate=pearsonr(scores[:, pc], log_rate).statistic,
                                spearman_rate=spearmanr(scores[:, pc], log_rate).statistic))
    summary = pd.DataFrame(records)
    summary.to_csv(output/'embedding_metrics.csv', index=False)
    pd.DataFrame(pcs).to_csv(output/'first_four_pc_rate_correlations.csv', index=False)
    predictions['observed_log10_hz'] = log_rate
    predictions.to_csv(output/'held_out_rate_predictions.csv', index=False)
    settings = old_provenance['analysis']
    xy = UMAP(n_neighbors=settings['neighbors'], min_dist=settings['min_dist'], metric='cosine',
              random_state=settings['seed'], n_jobs=1).fit_transform(trained[variant].astype(np.float32))
    prefix = 'rate_matched' if rate_matched else 'compressed'
    frame[f'{prefix}_umap_1'], frame[f'{prefix}_umap_2'] = xy.T
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite UMAP coordinates')
    frame.to_csv(output/'matched_umap_coordinates.csv', index=False)
    # Keep the established identity-analysis layout for the six-dimensional runner.
    new_frame = new_meta.iloc[rows].reset_index(drop=True)
    new_frame['trained_umap_1'], new_frame['trained_umap_2'] = xy.T
    new_frame.to_csv(compressed/'umap_coordinates_excluding_2025-04-08.csv', index=False)
    plot(frame, output, rate_matched=rate_matched)
    histories = []
    for name, folder in [('Original', baseline), (variant, compressed)]:
        h = pd.read_csv(folder.parent/'training_history.csv')
        if len(h) != 10 or h.epoch.iloc[-1] != 10:
            raise ValueError('Both experiments must complete exactly ten epochs')
        histories.append(h.assign(model=name))
    histories = pd.concat(histories, ignore_index=True)
    histories.to_csv(output/'matched_training_histories.csv', index=False)
    print(summary.to_string(index=False), flush=True)
    print(histories[histories.epoch.eq(10)][['model', 'train_loss', 'train_retrieval_accuracy']].to_string(index=False), flush=True)
    print(f'Saved comparison: {output}', flush=True)


def plot(frame, output, rate_matched=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    fields = [('animal', 'Animal'), ('session_label', 'Session'), ('label', 'Cell type'), ('sampled_firing_rate_hz', 'Firing rate')]
    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), ['#365C99', '#B36332', '#82559C', '#27877E'])),
        'session_label': dict(zip(frame.session_label.drop_duplicates(), plt.get_cmap('tab20').colors)),
        'label': {'Unlabeled': '#C8CDD3', 'D1': '#2378B5', 'D2': '#E58928'},
    }
    fig, axes = plt.subplots(2, 4, figsize=(23, 11))
    order = np.random.default_rng(0).permutation(len(frame))
    shuffled = frame.iloc[order]
    variant = 'Rate-matched negatives' if rate_matched else 'Rate compressed'
    candidate_prefix = 'rate_matched' if rate_matched else 'compressed'
    for row, (prefix, model) in enumerate([('trained', 'Original'), (candidate_prefix, variant)]):
        for column, (field, label) in enumerate(fields):
            ax = axes[row, column]
            points = shuffled
            if field == 'label':
                points = pd.concat([shuffled[shuffled.label.eq('Unlabeled')], shuffled[shuffled.label.ne('Unlabeled')]])
            numeric = field == 'sampled_firing_rate_hz'
            norm = LogNorm(frame[field].min(), frame[field].max()) if numeric else None
            ax.scatter(points[f'{prefix}_umap_1'], points[f'{prefix}_umap_2'],
                       c=points[field] if numeric else points[field].map(palettes[field]),
                       s=12, alpha=.85, linewidths=0, **({'cmap': 'viridis', 'norm': norm} if numeric else {}))
            ax.set(title=f'{model} · {label}', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
            ax.spines[['top', 'right']].set_visible(False)
            if numeric:
                bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, fraction=.045, pad=.03)
                ticks = [v for v in [1, 2, 5, 10, 20, 50, 100] if norm.vmin <= v <= norm.vmax]
                bar.set_ticks(ticks, labels=[str(v) for v in ticks])
                bar.minorticks_off()
                bar.set_label('Observed Hz; log scale')
            elif row == 0:
                handles = [Line2D([], [], linestyle='', marker='o', color=color, markersize=4,
                                  label='Untagged' if key == 'Unlabeled' else key) for key, color in palettes[field].items()]
                ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -.05), frameon=False,
                          fontsize=8, ncol=2 if field == 'session_label' else 3)
    fig.suptitle(f'nuCLR · {variant.lower()} · matched 10-epoch comparison', fontsize=21, weight='bold', y=.98)
    fig.text(.5, .94, f'{len(frame):,} identical CP/ACB neurons · 20 s context · 50% dropout · fresh seed-0 models · April 8 excluded from visualization',
             ha='center', fontsize=12)
    intervention = ('Original log1p spike inputs. Negative weights: Gaussian similarity in log2 recording rate (bandwidth 0.5, floor 0.05); total weight preserved.\n'
                    'Unchanged population attention, anchor weighting, sampled windows, and unit selection. Rate metadata enters only the loss.\n'
                    if rate_matched else
                    'Compression: log1p(count / sqrt(max(1, recording rate / 1 Hz))). Rate is fixed per neuron across eligible recording intervals.\n'
                    'Unchanged population attention, contrastive loss, sampled windows, and unit selection. Observed firing-rate colors use the original spike counts.\n')
    fig.text(.045, .025, intervention +
             'Independent cosine UMAP fits: 15 neighbors, min_dist 0.1, seed 0. Positions are not aligned across models; no percentile filtering.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.035, right=.97, top=.87, bottom=.15, hspace=.65, wspace=.18)
    filename = 'original_vs_rate_matched_umap.png' if rate_matched else 'original_vs_rate_compressed_umap.png'
    fig.savefig(output/filename, dpi=170, facecolor='white')
    plt.close(fig)
