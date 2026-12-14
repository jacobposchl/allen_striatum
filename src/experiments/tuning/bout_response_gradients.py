"""Continuous axes of normalized response shape, tested on independent trials."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import cut_tree
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.experiments.tuning.bout_response_vectors import (
    CONDITIONS, normalized, distance_matrix, hierarchy, joint_indices, split_vectors)


def reconstruction_errors(train, test, dimensions, cluster_counts, seed=42):
    """Fit only training trials; predict the same responses in independent trials.

    Error is mean squared vector length on unit-normalized response shapes.
    Predictions are not renormalized: both models can shrink noisy responses.
    """
    model = PCA(n_components=max(dimensions), svd_solver='full').fit(train)
    scores = model.transform(train)
    mean = np.broadcast_to(model.mean_, test.shape)
    baseline_error = np.mean(np.sum((test - mean) ** 2, axis=1))
    records = [dict(model='mean', complexity=0, error=baseline_error, improvement=0.)]
    for dimension in dimensions:
        predicted = model.mean_ + scores[:, :dimension] @ model.components_[:dimension]
        error = np.mean(np.sum((test - predicted) ** 2, axis=1))
        records.append(dict(model='continuous', complexity=dimension, error=error,
                            improvement=1 - error / baseline_error))
    tree = hierarchy(distance_matrix(train))
    for k in cluster_counts:
        labels = cut_tree(tree, n_clusters=k).ravel()
        centers = np.stack([train[labels == i].mean(axis=0) for i in range(k)])
        error = np.mean(np.sum((test - centers[labels]) ** 2, axis=1))
        records.append(dict(model='clusters', complexity=k, error=error,
                            improvement=1 - error / baseline_error))
        # A centroid-optimized comparison avoids relying only on average linkage.
        centers_model = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(train)
        predicted = centers_model.cluster_centers_[centers_model.labels_]
        error = np.mean(np.sum((test - predicted) ** 2, axis=1))
        records.append(dict(model='kmeans', complexity=k, error=error,
                            improvement=1 - error / baseline_error))
    return records


def fit_gradient(values, times):
    features = normalized(values)
    model = PCA(svd_solver='full').fit(features)
    scores = model.transform(features)
    evoked = features.reshape(len(values), -1, len(times))[:, :, (times >= 0) & (times < 1)].mean(axis=(1, 2))
    # Fix arbitrary component signs for interpretable, repeatable plots.
    for axis in range(len(model.components_)):
        sign = (np.sign(np.corrcoef(scores[:, axis], evoked)[0, 1]) if axis == 0 else
                np.sign(model.components_[axis, np.argmax(np.abs(model.components_[axis]))]))
        if sign < 0:
            model.components_[axis] *= -1
            scores[:, axis] *= -1
    return model, scores, evoked


def plot_gradient(cfg, name, points, values, times, model, scores, evoked):
    output = resolve(cfg.output)
    order = np.argsort(scores[:, 0], kind='stable')
    features = normalized(values)
    colors = plt.get_cmap('coolwarm')(np.linspace(.05, .95, int(cfg.profile_slices)))
    slices = np.array_split(order, int(cfg.profile_slices))
    fraction = model.explained_variance_ratio_
    title = 'Neuron–family response gradient' if name == 'families' else 'Joint four-family neuron gradient'
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    dots = axes[0, 0].scatter(scores[:, 0], scores[:, 1], c=evoked, cmap='coolwarm', s=24)
    axes[0, 0].set(xlabel=f'Shape axis 1 ({fraction[0]:.1%} variance)',
                   ylabel=f'Shape axis 2 ({fraction[1]:.1%} variance)', title='Continuous response-shape coordinates')
    fig.colorbar(dots, ax=axes[0, 0], label='Mean normalized change, 0–1 s')
    bins = np.linspace(scores[:, 0].min(), scores[:, 0].max(), 18)
    if name == 'families':
        for condition in CONDITIONS:
            axes[0, 1].hist(scores[points.condition.eq(condition), 0], bins=bins, histtype='step',
                            lw=1.6, label=condition.replace('_', ' '))
        axes[0, 1].legend(fontsize=8)
    else:
        axes[0, 1].hist(scores[:, 0], bins=bins, color='#426d88', alpha=.8)
    axes[0, 1].set(xlabel='Shape axis 1', ylabel='Responses' if name == 'families' else 'Neurons',
                   title='Axis distribution: check for gaps and overlap')
    limit = np.quantile(np.abs(features), .99)
    image = axes[1, 0].imshow(features[order], aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                              interpolation='nearest', extent=[0, features.shape[1], len(order), 0])
    axes[1, 0].set(ylabel='Sorted by shape axis 1: low → high', title='Individual responses, without cluster labels')
    if name == 'families':
        axes[1, 0].set_xticks([0, 5, 15, 25, 35], ['−0.5', '0', '1', '2', '3'])
        axes[1, 0].set_xlabel('Time from onset (s)')
        axes[1, 0].axvline(5, color='black', lw=.8, ls='--')
    else:
        axes[1, 0].set_xticks(np.arange(4) * len(times) + len(times) / 2,
                             [c.replace('_', '\n') for c in CONDITIONS])
        for boundary in np.arange(1, 4) * len(times):
            axes[1, 0].axvline(boundary - .5, color='black', lw=.8)
    fig.colorbar(image, ax=axes[1, 0], label='Unit-length rate-minus-baseline response')
    for i, (ids, color) in enumerate(zip(slices, colors)):
        curves = features[ids].reshape(len(ids), -1, len(times)).mean(axis=1)
        axes[1, 1].plot(times, curves.mean(axis=0), color=color, lw=2,
                        label=f'{i+1}: axis {scores[ids, 0].mean():+.2f} (n={len(ids)})')
    axes[1, 1].axhline(0, color='#888', lw=.5)
    axes[1, 1].axvline(0, color='#888', lw=.6, ls='--')
    axes[1, 1].set(xlabel='Time from onset (s)', ylabel='Mean unit-length response',
                   title='Equal-count slices of axis 1 (not clusters)')
    axes[1, 1].legend(fontsize=8)
    fig.suptitle(f'{title} · {len(values)} vectors', fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(output / f'{name}_gradient.png', dpi=170)
    plt.close(fig)

    # Family-resolved curves retain physical rates and expose condition differences.
    fig, axes = plt.subplots(len(slices), 4, figsize=(17, 2.1 * len(slices)), sharex=True, squeeze=False)
    summaries = []
    for row, ids in enumerate(slices):
        for c, condition in enumerate(CONDITIONS):
            curves = (values[ids[points.iloc[ids].condition.eq(condition)]] if name == 'families'
                      else values[ids].reshape(len(ids), 4, len(times))[:, c])
            ax = axes[row, c]
            if len(curves):
                ax.fill_between(times, *np.quantile(curves, [.25, .75], axis=0), color=colors[row], alpha=.25)
                ax.plot(times, curves.mean(axis=0), color=colors[row], lw=2)
                for t, mean in zip(times, curves.mean(axis=0)):
                    summaries.append(dict(axis_slice=row+1, condition=condition, count=len(curves),
                                          mean_axis_score=scores[ids, 0].mean(), time_s=t, mean_hz=mean))
            ax.axhline(0, color='#888', lw=.5)
            ax.axvline(0, color='#888', lw=.6, ls='--')
            ax.text(.98, .92, f'n={len(curves)}', transform=ax.transAxes, ha='right', va='top', fontsize=8)
            if row == 0:
                ax.set_title(condition.replace('_', ' '))
            if c == 0:
                ax.set_ylabel(f'Slice {row+1}\nRate − baseline (Hz)')
    for ax in axes[-1]:
        ax.set_xlabel('Time from onset (s)')
    fig.suptitle(f'{title}: low to high axis 1 · mean and 25–75% interval', fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(output / f'{name}_gradient_profiles.png', dpi=150)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / f'{name}_gradient_profiles.csv', index=False)


def validate(cfg, points, trials, joint):
    records, stability = [], []
    rng = np.random.default_rng(int(cfg.seed))
    for repeat in range(int(cfg.split_repeats)):
        first, second = split_vectors(points, trials, rng)
        for name, a, b in [('families', first, second),
                           ('joint', first[joint].reshape(len(joint), -1), second[joint].reshape(len(joint), -1))]:
            a, b = normalized(a), normalized(b)
            pa, pb = PCA(n_components=3, svd_solver='full').fit(a), PCA(n_components=3, svd_solver='full').fit(b)
            sa, sb = pa.transform(a), pb.transform(b)
            alignment = pa.components_ @ pb.components_.T
            for axis in range(3):
                sign = 1 if alignment[axis, axis] >= 0 else -1
                stability.append(dict(repeat=repeat, representation=name, axis=axis+1,
                                      rank_correlation=spearmanr(sa[:, axis], sign * sb[:, axis]).statistic,
                                      component_cosine=abs(alignment[axis, axis]),
                                      three_axis_subspace_overlap=np.sum(alignment ** 2) / 3))
            for direction, train, test in [('A_to_B', a, b), ('B_to_A', b, a)]:
                for record in reconstruction_errors(train, test, list(cfg.pca_dimensions), list(cfg.cluster_counts), int(cfg.seed)):
                    records.append(dict(repeat=repeat, direction=direction, representation=name, **record))
    scores, stability = pd.DataFrame(records), pd.DataFrame(stability)
    output = resolve(cfg.output)
    scores.to_csv(output / 'heldout_reconstruction.csv', index=False)
    stability.to_csv(output / 'axis_stability.csv', index=False)
    summary = scores.groupby(['representation', 'model', 'complexity']).agg(
        mean_error=('error', 'mean'), mean_improvement=('improvement', 'mean'),
        split_sd=('improvement', 'std')).reset_index()
    summary.to_csv(output / 'heldout_reconstruction_summary.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, name in zip(axes[:2], ['families', 'joint']):
        for method, label, color in [('continuous', 'Continuous PCA dimensions', '#167c91'),
                                      ('clusters', 'Hierarchy cluster templates', '#be7133'),
                                      ('kmeans', 'K-means cluster templates', '#7c58a4')]:
            part = summary.loc[summary.representation.eq(name) & summary.model.eq(method)]
            ax.errorbar(part.complexity, part.mean_improvement * 100, yerr=part.split_sd * 100,
                        fmt='o-', color=color, label=label, capsize=3)
        ax.axhline(0, color='#888', lw=.6)
        ax.set(title='35-bin family responses' if name == 'families' else '140-bin joint neurons',
               xlabel='Number of dimensions or clusters', ylabel='Held-out improvement over mean (%)')
        ax.legend(fontsize=8)
    for name, color in [('families', '#167c91'), ('joint', '#be7133')]:
        part = stability.loc[stability.representation.eq(name)].groupby('axis').rank_correlation.agg(['mean', 'std'])
        axes[2].errorbar(part.index, part['mean'], yerr=part['std'], fmt='o-', label=name, color=color, capsize=3)
    axes[2].set(title='Independent trial halves: axis ordering', xlabel='Shape axis', ylabel='Spearman rank correlation',
                xticks=[1, 2, 3], ylim=(-.05, 1.05))
    axes[2].legend(fontsize=8)
    fig.suptitle('Trial-split validation · error bars: variability across splits, not confidence intervals', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(output / 'gradient_validation.png', dpi=170)
    plt.close(fig)
    print(summary.to_string(index=False), flush=True)
    print(stability.groupby(['representation', 'axis'])[['rank_correlation', 'component_cosine']].mean().to_string(), flush=True)


def plot_label_distributions(cfg):
    """Compare recorded labels on fixed joint axes, counting each neuron once."""
    output = resolve(cfg.output)
    points = pd.read_csv(output / 'joint_gradient_coordinates.csv')
    variance = pd.read_csv(output / 'joint_variance.csv').set_index('axis')
    if not points.unit_id.is_unique or not np.isfinite(points[['axis_1', 'axis_2', 'axis_3']]).all().all():
        raise ValueError('Expected one finite coordinate per neuron on each joint axis')
    if not set(points.region) <= {'CP', 'ACB'} or not set(points.cell_type) <= {'D1', 'D2', 'Unlabeled'}:
        raise ValueError('Unexpected region or cell-type annotations')
    comparisons = [('region', ['CP', 'ACB'], ['#c99419', '#334b62']),
                   ('cell_type', ['D1', 'D2'], ['#7b3294', '#008837'])]
    rng = np.random.default_rng(int(cfg.seed))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex='col')
    summaries = []
    for row, (field, labels, colors) in enumerate(comparisons):
        for col in range(3):
            axis = f'axis_{col+1}'
            ax = axes[row, col]
            groups = [points.loc[points[field].eq(label), axis].to_numpy() for label in labels]
            if any(len(values) == 0 for values in groups):
                raise ValueError(f'Empty group in {field} comparison')
            boxes = ax.boxplot(groups, positions=[0, 1], vert=False, widths=.38,
                               patch_artist=True, showfliers=False,
                               medianprops={'color': 'black', 'linewidth': 1.8},
                               whiskerprops={'color': '#555555'}, capprops={'color': '#555555'})
            for position, (label, color, values, box) in enumerate(zip(labels, colors, groups, boxes['boxes'])):
                box.set(facecolor=color, alpha=.18, edgecolor=color)
                ax.scatter(values, position + rng.uniform(-.12, .12, len(values)),
                           color=color, s=29, alpha=.8, linewidths=.4, edgecolors='white', zorder=3)
                q25, median, q75 = np.quantile(values, [.25, .5, .75])
                summaries.append(dict(comparison=field, group=label, axis=col+1, neurons=len(values),
                                      mean=values.mean(), median=median, q25=q25, q75=q75))
            all_values = points[axis].to_numpy()
            padding = max(np.ptp(all_values) * .08, .01)
            ax.set(xlim=(all_values.min()-padding, all_values.max()+padding), ylim=(1.55, -.55),
                   yticks=[0, 1], yticklabels=[f'{label} (n={len(values)})' for label, values in zip(labels, groups)],
                   xlabel=f'Axis {col+1} score')
            ax.axvline(0, color='#aaaaaa', lw=.7, ls='--', zorder=0)
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', length=0)
            if row == 0:
                ax.set_title(f'Axis {col+1} · {variance.loc[col+1, "explained_variance"]:.1%} variance', fontsize=14)
    axes[0, 0].set_ylabel('Brain region', labelpad=10, fontsize=12)
    axes[1, 0].set_ylabel('Recorded cell type', labelpad=10, fontsize=12)
    unlabeled = int(points.cell_type.eq('Unlabeled').sum())
    fig.suptitle('CP and ACB · D1 and D2 along three response-shape axes', fontsize=19, y=.98)
    fig.text(.5, .92, f'Joint four-family axes · {len(points)} neurons · one point per neuron · '
             'finite drift_ptp and default_qc = True', ha='center', fontsize=11)
    fig.text(.5, .025, 'Boxes: median and middle 50%; whiskers: up to 1.5 × IQR. '
             f'{unlabeled} unlabeled neurons are included in the region panels only.', ha='center', fontsize=10)
    fig.subplots_adjust(left=.09, right=.985, top=.83, bottom=.12, hspace=.48, wspace=.40)
    path = output / 'joint_axis_label_distributions.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / 'joint_axis_label_summary.csv', index=False)
    print(pd.crosstab(points.region, points.cell_type).to_string(), flush=True)
    print(path, flush=True)


def plot_axis_profiles(cfg, axis):
    """Show one fixed joint axis in isolation and observed low-to-high responses."""
    source, output = resolve(cfg.source), resolve(cfg.output)
    coordinates = pd.read_csv(output / 'joint_gradient_coordinates.csv')
    vectors = pd.read_csv(source / 'joint_vectors_hz.csv').set_index('unit_id').loc[coordinates.unit_id]
    with np.load(source / 'cache/trial_vectors.npz') as cache:
        times = (cache['bin_edges_s'][:-1] + cache['bin_edges_s'][1:]) / 2
    columns = [f'{condition}:{time:.2f}s' for condition in CONDITIONS for time in times]
    values = vectors[columns].to_numpy()
    features = normalized(values)
    loadings = pd.read_csv(output / 'joint_axis_loadings.csv').to_numpy()
    mean = features.mean(axis=0)
    np.testing.assert_allclose((features - mean) @ loadings.T,
                               coordinates[['axis_1', 'axis_2', 'axis_3']], atol=1e-10)
    scores = coordinates[f'axis_{axis}'].to_numpy()
    slices = np.array_split(np.argsort(scores, kind='stable'), 3)
    levels = np.quantile(scores, [.1, .5, .9])
    names, colors = ['Low', 'Middle', 'High'], ['#3165ae', '#777777', '#c93f36']
    isolated = (mean + levels[:, None] * loadings[axis-1]).reshape(3, 4, len(times))
    observed_shape = np.stack([features[ids].mean(axis=0) for ids in slices]).reshape(3, 4, len(times))
    observed_hz = np.stack([values[ids].mean(axis=0) for ids in slices]).reshape(3, 4, len(times))
    fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True, sharey='row')
    profiles = []
    row_names = ['Axis effect alone', 'Observed response shapes', 'Observed rates']
    ylabels = ['Normalized response', 'Normalized response', 'Rate minus baseline (Hz)']
    for row, curves in enumerate([isolated, observed_shape, observed_hz]):
        for c, condition in enumerate(CONDITIONS):
            ax = axes[row, c]
            for group, (name, color, ids) in enumerate(zip(names, colors, slices)):
                score = levels[group] if row == 0 else scores[ids].mean()
                label = f'{name}: {score:+.2f}' if row == 0 else f'{name} (n={len(ids)})'
                ax.plot(times, curves[group, c], color=color, lw=2, label=label)
                profiles.extend(dict(view=row_names[row], group=name, condition=condition,
                                     axis=axis, axis_score=score, neurons=0 if row == 0 else len(ids),
                                     time_s=t, value=v) for t, v in zip(times, curves[group, c]))
            ax.axvline(0, color='#888888', ls='--', lw=.7)
            ax.axhline(0, color='#888888', lw=.6)
            ax.set_xlim(times[0]-.05, times[-1]+.05)
            ax.spines[['top', 'right']].set_visible(False)
            if row == 0:
                ax.set_title(condition.replace('_', ' ').upper(), fontsize=13)
            if c == 0:
                ax.set_ylabel(f'{row_names[row]}\n{ylabels[row]}', fontsize=11)
                ax.legend(fontsize=9, loc='upper right')
            if row == 2:
                ax.set_xlabel('Time from lick-bout onset (s)')
    variance = pd.read_csv(output / 'joint_variance.csv').set_index('axis').loc[axis, 'explained_variance']
    fig.suptitle(f'Response shapes along axis {axis} · {variance:.1%} of joint shape variance', fontsize=20, y=.98)
    fig.text(.5, .93, 'Top: vary only this axis (10th, 50th, 90th percentiles); all other axes held at their mean.',
             ha='center', fontsize=11)
    fig.text(.5, .90, f'Middle and bottom: same {len(values)} neurons split into equal-count low, middle, high slices; '
             'other response features can also vary.', ha='center', fontsize=11)
    fig.subplots_adjust(left=.085, right=.985, top=.84, bottom=.08, wspace=.18, hspace=.34)
    path = output / f'joint_axis_{axis}_response_shapes.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(profiles).to_csv(output / f'joint_axis_{axis}_response_shapes.csv', index=False)
    assignments = coordinates.copy()
    assignments['axis_slice'] = ''
    for ids, name in zip(slices, names):
        assignments.loc[ids, 'axis_slice'] = name
    assignments.to_csv(output / f'joint_axis_{axis}_slices.csv', index=False)
    print(assignments.groupby('axis_slice')[f'axis_{axis}'].agg(['size', 'min', 'median', 'max']).to_string())
    print(path, flush=True)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    points = pd.read_csv(source / 'response_vectors_hz.csv')
    with np.load(source / 'cache/trial_vectors.npz') as cache:
        times = (cache['bin_edges_s'][:-1] + cache['bin_edges_s'][1:]) / 2
        trials = [(cache['trial_ids'][cache['response_index'] == i],
                   cache['values'][cache['response_index'] == i]) for i in range(len(points))]
    values = points[[f'{t:.2f}s' for t in times]].to_numpy()
    np.testing.assert_allclose(values, np.stack([v.mean(axis=0) for _, v in trials]), atol=1e-10)
    points = points.drop(columns=[f'{t:.2f}s' for t in times])
    joint = joint_indices(points)
    joint_points = points.iloc[joint[:, 0]][['unit_id', 'region', 'cell_type']].reset_index(drop=True)
    joint_values = values[joint].reshape(len(joint), -1)
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for name, metadata, responses in [('families', points, values), ('joint', joint_points, joint_values)]:
            model, scores, evoked = fit_gradient(responses, times)
            coordinates = metadata.copy()
            for axis in range(3):
                coordinates[f'axis_{axis+1}'] = scores[:, axis]
            coordinates['normalized_mean_change_0_to_1s'] = evoked
            coordinates.to_csv(output / f'{name}_gradient_coordinates.csv', index=False)
            pd.DataFrame(dict(axis=np.arange(1, len(model.explained_variance_ratio_)+1),
                              explained_variance=model.explained_variance_ratio_,
                              cumulative_variance=np.cumsum(model.explained_variance_ratio_))).to_csv(
                                  output / f'{name}_variance.csv', index=False)
            pd.DataFrame(model.components_[:3]).to_csv(output / f'{name}_axis_loadings.csv', index=False)
            plot_gradient(cfg, name, metadata, responses, times, model, scores, evoked)
            print(f'{name}: variance explained by first 3 axes: {model.explained_variance_ratio_[:3]}', flush=True)
        validate(cfg, points, trials, joint)
    plot_label_distributions(cfg)
    print(output, flush=True)
