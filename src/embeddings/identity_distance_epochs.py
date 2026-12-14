"""Direct within- versus between-identity cosine distances across training epochs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits


def group_distances(distances, labels):
    """Average over every eligible peer for each anchor, excluding self-pairs."""
    labels = np.asarray(labels)
    if distances.shape != (len(labels), len(labels)) or not np.isfinite(distances).all():
        raise ValueError('Expected a finite square distance matrix matching the labels')
    same = labels[:, None] == labels[None, :]
    different = ~same
    np.fill_diagonal(same, False)
    same_count, different_count = same.sum(axis=1), different.sum(axis=1)
    if (same_count == 0).any() or (different_count == 0).any():
        raise ValueError('Every anchor needs both same-group and different-group peers')
    within = np.where(same, distances, 0).sum(axis=1)/same_count
    between = np.where(different, distances, 0).sum(axis=1)/different_count
    gap = between-within
    relative_gap = np.divide(gap, between, out=np.full(len(labels), np.nan), where=between > 0)
    return pd.DataFrame(dict(same_distance=within, different_distance=between, gap=gap,
                             relative_gap=relative_gap, same_peers=same_count, different_peers=different_count))


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for row, grouping in enumerate(['session', 'animal']):
        values = summary.loc[summary.grouping.eq(grouping)].sort_values('epoch')
        ax, gap_ax = axes[row]
        ax.plot(values.epoch, values.same_distance, 'o-', color='#2876A7', ms=3, lw=1.6, label=f'Same {grouping}')
        ax.plot(values.epoch, values.different_distance, 'o-', color='#C7732D', ms=3, lw=1.6, label=f'Different {grouping}')
        ax.set(title=f'{grouping.capitalize()} identity · average distance', ylabel='Mean cosine distance')
        ax.legend(frameon=False, fontsize=10)
        gap_ax.fill_between(values.epoch, values.gap_q25, values.gap_q75, color='#427E69', alpha=.15,
                            label='Middle 50% of neuron gaps')
        gap_ax.plot(values.epoch, values.gap, 'o-', color='#28765A', ms=3, lw=1.7, label='Mean neuron gap')
        gap_ax.axhline(0, color='#77818B', ls='--', lw=1)
        trained = values.loc[values.epoch.gt(0)]
        minimum = trained.loc[trained.gap.idxmin()]
        gap_ax.scatter(minimum.epoch, minimum.gap, marker='*', s=100, color='#BA2347', zorder=5)
        gap_ax.set(title=f'{grouping.capitalize()} identity · between minus within', ylabel='Cosine-distance gap')
        gap_ax.text(.04, .96, f'Lowest trained mean gap: epoch {int(minimum.epoch)}',
                    transform=gap_ax.transAxes, va='top', fontsize=10, color='#9C1C3C')
        gap_ax.legend(frameon=False, fontsize=9, loc='lower right')
        for panel in (ax, gap_ax):
            panel.set_xlabel('Training epoch (0 = untrained)')
            panel.spines[['top', 'right']].set_visible(False)
            panel.grid(axis='y', color='#E5E9ED', lw=.6)
            panel.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    fig.suptitle('Identity separation from pairwise embedding distances', fontsize=22, y=.985)
    fig.text(.5, .938, '1,016 matched CP/ACB neurons · all epochs 0–50 · original 128D mean embeddings · cosine distance',
             fontsize=12, ha='center')
    fig.text(.055, .025,
             'For each anchor: mean distance to all same-identity peers versus all different-identity peers; self excluded. '
             'Curves give every anchor equal weight.\n'
             'Positive gap = same-identity neurons are closer. Shading is variation across neurons, not a confidence interval. '
             'Same-animal peers include same-session neurons.\n'
             'All embeddings use matched windows. No decoder or UMAP; no centering, regression, or identity correction.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.075, right=.975, bottom=.16, top=.86, hspace=.40, wspace=.28)
    fig.savefig(output/'identity_distance_across_epochs.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    run_dir, output = Path(cfg.run_dir).resolve(), Path(cfg.output).resolve()
    epochs = list(map(int, cfg.epochs))
    if epochs != sorted(set(epochs)) or len(epochs) < 2 or epochs[0] < 0:
        raise ValueError('Use at least two unique increasing nonnegative epochs')
    baseline = run_dir/'identity_analysis'
    baseline_info = json.loads((baseline/'provenance.json').read_text())
    metadata = pd.read_csv(baseline/'unit_metadata.csv', dtype={'animal': str})
    if metadata.duplicated(['recording_id', 'source_unit_row']).any():
        raise ValueError('Duplicate neuron identities')
    keep = metadata.included_in_analysis.to_numpy(bool)
    frame = metadata.loc[keep].reset_index(drop=True)
    rows, summaries, by_identity = [], [], []
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml', resolve=True)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for epoch in epochs:
            if epoch in (0, 10):
                folder = baseline
            else:
                folder = run_dir/'epoch_umaps'/f'epoch_{epoch:04d}'
                if not (folder/'neuron_embeddings.npz').exists():
                    folder = run_dir/'identity_decoding_epochs'/'cache'/f'epoch_{epoch:04d}'
                info = json.loads((folder/'provenance.json').read_text())
                if info['data_fingerprint'] != baseline_info['data_fingerprint'] or info['epoch'] != epoch:
                    raise ValueError('Cached embeddings have inconsistent provenance')
                pd.testing.assert_frame_equal(metadata, pd.read_csv(folder/'unit_metadata.csv', dtype={'animal': str}))
                pd.testing.assert_frame_equal(pd.read_csv(baseline/'sampled_windows.csv'), pd.read_csv(folder/'sampled_windows.csv'))
            with np.load(folder/'neuron_embeddings.npz') as arrays:
                vectors = arrays['initial' if epoch == 0 else 'trained'][keep].astype(np.float64)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if vectors.shape != (len(frame), 128) or not np.isfinite(vectors).all() or (norms == 0).any():
                raise ValueError('Invalid embedding matrix')
            vectors = vectors/norms
            distances = np.clip(1-vectors@vectors.T, 0, 2)
            local = frame[['recording_id', 'source_unit_row', 'id', 'animal', 'session_label']].copy()
            local['epoch'] = epoch
            for grouping, column in [('session', 'recording_id'), ('animal', 'animal')]:
                scores = group_distances(distances, frame[column].to_numpy())
                for field in scores:
                    local[f'{grouping}_{field}'] = scores[field]
                summaries.append(dict(epoch=epoch, grouping=grouping, neurons=len(frame),
                                      same_distance=scores.same_distance.mean(), different_distance=scores.different_distance.mean(),
                                      gap=scores.gap.mean(), gap_median=scores.gap.median(), gap_q25=scores.gap.quantile(.25),
                                      gap_q75=scores.gap.quantile(.75), relative_gap=scores.relative_gap.mean(),
                                      fraction_positive_gap=(scores.gap > 0).mean()))
                per_group = scores.assign(identity=frame[column]).groupby('identity').mean(numeric_only=True).reset_index()
                per_group['epoch'], per_group['grouping'] = epoch, grouping
                by_identity.append(per_group)
            rows.append(local)
    pd.concat(rows, ignore_index=True).to_csv(output/'neuron_identity_distances.csv', index=False)
    pd.concat(by_identity, ignore_index=True).to_csv(output/'distances_by_identity.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'summary_by_epoch.csv', index=False)
    plot(summary, output)
    for grouping, values in summary.groupby('grouping'):
        print(f'{grouping}: lowest trained gaps\n'+values.loc[values.epoch.gt(0)].nsmallest(5, 'gap').to_string(index=False), flush=True)
        print(values.loc[values.epoch.isin([0, 1, 10, 20, 30, 40, 50])].to_string(index=False), flush=True)
    print(f'Saved {output}', flush=True)
