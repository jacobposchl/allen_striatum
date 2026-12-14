"""PCA of non-overlapping neuron × five-trial response vectors."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials
from src.experiments.tuning.bout_pc1_trajectories import load_trial_responses, FAMILIES

NUMERIC = [('recording_min', 'Recording time'),
           ('chosen_reward_probability', 'Chosen reward probability'),
           ('duration_s', 'Bout duration'), ('baseline_hz', 'Baseline firing rate'),
           ('response_rate_hz', 'Response firing rate'),
           ('response_magnitude_hz', 'Response magnitude')]
FEATURES = ['CP vs ACB', 'D1 vs D2 · region adjusted', 'Tagged vs untagged · region adjusted'] + [label for _, label in NUMERIC]


def pearson(x, y):
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[finite], np.asarray(y)[finite]
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def associations(table, n_pcs):
    """Between-neuron categorical effects and neuron-centered numerical effects."""
    columns = [f'pc{i}' for i in range(1, n_pcs+1)]
    neurons = table.groupby('unit_id')[columns].mean().join(
        table.drop_duplicates('unit_id').set_index('unit_id')[['region', 'cell_type']])
    rows = []
    for pc, column in enumerate(columns, start=1):
        y = neurons[column].to_numpy()
        region = neurons.region.eq('CP').to_numpy(dtype=float)
        rows.append(dict(pc=pc, feature=FEATURES[0], correlation=pearson(region, y),
                         n_neurons=len(neurons), level='between_neurons'))
        for tagged_only, feature in [(True, FEATURES[1]), (False, FEATURES[2])]:
            selected = neurons.cell_type.isin(['D1', 'D2']).to_numpy() if tagged_only else np.ones(len(neurons), bool)
            x = (neurons.cell_type.eq('D1') if tagged_only else neurons.cell_type.isin(['D1', 'D2'])).to_numpy(dtype=float)[selected]
            target = y[selected]
            design = np.column_stack([np.ones(selected.sum()), region[selected]])
            x = x-design @ np.linalg.lstsq(design, x, rcond=None)[0]
            target = target-design @ np.linalg.lstsq(design, target, rcond=None)[0]
            rows.append(dict(pc=pc, feature=feature, correlation=pearson(x, target),
                             n_neurons=selected.sum(), level='between_neurons_region_adjusted'))
        for variable, label in NUMERIC:
            valid = table.loc[np.isfinite(table[variable]) & np.isfinite(table[column])].copy()
            centered = valid[[variable, column]]-valid.groupby('unit_id')[[variable, column]].transform('mean')
            rows.append(dict(pc=pc, feature=label,
                             correlation=pearson(centered[variable].to_numpy(), centered[column].to_numpy()),
                             n_neurons=valid.unit_id.nunique(), level='within_neuron_centered'))
    return pd.DataFrame(rows)


def run(cfg):
    pca_cfg, points, ids, _, trials, responses, baselines, mean_rates = load_trial_responses(cfg)
    response_cfg = OmegaConf.load(resolve(pca_cfg.response_config))
    annotation = points.drop_duplicates('unit_id').set_index('unit_id').loc[ids, ['region', 'cell_type']]
    assert not points.groupby('unit_id').region.nunique().gt(1).any()
    assert not points.groupby('unit_id').cell_type.nunique().gt(1).any()
    with Recording(response_cfg.recording) as recording:
        audited, _ = audit_trials(recording)
    matched = audited.loc[trials.trial_index]
    assert matched.usable.all()
    left = trials.condition.str.startswith('left_').to_numpy()
    np.testing.assert_array_equal(matched.animal_response, np.where(left, 0, 1))
    np.testing.assert_array_equal(matched.rewarded.astype(bool), trials.condition.str.endswith('_reward'))
    trials['chosen_reward_probability'] = np.where(left, matched.reward_probabilityL, matched.reward_probabilityR)
    assert trials.chosen_reward_probability.between(0, 1).all()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    block_size, n_pcs = int(cfg.block_trials), int(cfg.display_pcs)
    assert block_size > 0 and n_pcs > 0
    results, all_variance, all_scores, all_associations, membership, support = [], [], [], [], [], []
    for family in FAMILIES:
        indices = np.flatnonzero(trials.condition.eq(family))
        n_blocks = len(indices)//block_size
        block_indices = indices[:n_blocks*block_size].reshape(n_blocks, block_size)
        assert len(np.unique(block_indices)) == block_indices.size
        averaged = responses[block_indices].mean(axis=1)
        magnitude = np.linalg.norm(averaged, axis=-1)
        valid = np.isfinite(averaged).all(axis=-1) & (magnitude > 1e-12)
        x = averaged[valid]/magnitude[valid, None]
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-12)
        block_id, unit_index = np.nonzero(valid)
        table = pd.DataFrame(dict(condition=family, block_id=block_id+1, unit_id=ids[unit_index],
                                  region=annotation.region.to_numpy()[unit_index],
                                  cell_type=annotation.cell_type.to_numpy()[unit_index],
                                  response_magnitude_hz=magnitude[valid]))
        for name, values in [('baseline_hz', baselines), ('response_rate_hz', mean_rates)]:
            table[name] = values[block_indices].mean(axis=1)[valid]
        for variable, original in [('recording_min', 'onset_s'), ('duration_s', 'duration_s'),
                                   ('chosen_reward_probability', 'chosen_reward_probability')]:
            values = trials[original].to_numpy()[block_indices].mean(axis=1)
            table[variable] = values[block_id]/(60 if variable == 'recording_min' else 1)
        with threadpool_limits(limits=int(pca_cfg.cpu_threads)):
            model = PCA(svd_solver='full')
            scores = model.fit_transform(x)
        assert len(model.components_) >= n_pcs
        np.testing.assert_allclose(model.inverse_transform(scores), x, atol=1e-10)
        np.testing.assert_allclose(model.explained_variance_ratio_.sum(), 1)
        for pc in range(n_pcs):
            table[f'pc{pc+1}'] = scores[:, pc]
        # Repeatable numerical inputs/models are saved separately from presentation files.
        np.savez_compressed(cache / f'{family}_pca.npz', normalized_vectors=x,
                            components=model.components_, mean=model.mean_,
                            explained_variance_ratio=model.explained_variance_ratio_,
                            unit_id=table.unit_id.to_numpy(), block_id=table.block_id.to_numpy())
        associated = associations(table, n_pcs)
        associated.insert(0, 'condition', family)
        all_associations.append(associated)
        all_scores.append(table)
        cumulative = np.cumsum(model.explained_variance_ratio_)
        all_variance.extend(dict(condition=family, pc=i+1, explained_variance=value,
                                 cumulative_variance=cumulative[i])
                            for i, value in enumerate(model.explained_variance_ratio_))
        for b, trial_indices in enumerate(block_indices, start=1):
            membership.extend(dict(condition=family, block_id=b, trial_index=trials.iloc[i].trial_index,
                                   condition_trial=trials.iloc[i].condition_trial) for i in trial_indices)
        support.append(dict(condition=family, n_trials=len(indices), n_blocks=n_blocks,
                            trailing_trials_omitted=len(indices)-block_indices.size,
                            candidate_vectors=valid.size, retained_vectors=valid.sum(),
                            zero_vectors=((magnitude <= 1e-12) & np.isfinite(magnitude)).sum(),
                            nonfinite_vectors=(~np.isfinite(averaged).all(axis=-1)).sum(),
                            n_neurons=table.unit_id.nunique()))
        results.append((family, model.explained_variance_ratio_[:n_pcs], associated, len(table), n_blocks))
        print(f'{family}: {n_blocks} blocks/neuron, {len(table)}/{valid.size} vectors; '
              f'PC1={cumulative[0]:.1%}, PC1–4={cumulative[3]:.1%}, PC1–10={cumulative[n_pcs-1]:.1%}', flush=True)
    pd.concat(all_scores, ignore_index=True).to_csv(output / 'block_pc_scores.csv', index=False)
    pd.concat(all_associations, ignore_index=True).to_csv(output / 'pc_feature_associations.csv', index=False)
    pd.DataFrame(all_variance).to_csv(output / 'pca_explained_variance.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'block_support.csv', index=False)
    pd.DataFrame(membership).to_csv(output / 'block_trial_membership.csv', index=False)
    plot_variance(results, output, block_size)
    plot_associations(results, output, block_size)
    print(pd.DataFrame(support).to_string(index=False), flush=True)


def plot_variance(results, output, block_size):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(left=.08, right=.92, bottom=.10, top=.84, hspace=.4, wspace=.42)
    maximum = max(variance.max() for _, variance, _, _, _ in results)*1.2
    for ax, (family, variance, _, count, blocks) in zip(axes.ravel(), results):
        pcs = np.arange(1, len(variance)+1)
        ax.bar(pcs, variance, color='#365d81', label='Individual PC')
        ax.set(xticks=pcs, ylim=(0, maximum), xlabel='PC', ylabel='Variance explained by PC',
               title=f'{family.replace("_", " · ").upper()}\n{count:,} vectors · {blocks} blocks/neuron')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)
        right = ax.twinx()
        right.plot(pcs, np.cumsum(variance), 'o-', color='#d67b23', lw=2, markersize=4)
        right.set(ylim=(0, 1), ylabel='Cumulative variance explained')
        right.yaxis.set_major_formatter(PercentFormatter(1))
        right.tick_params(axis='y', colors='#a45815')
        right.yaxis.label.set_color('#a45815')
        ax.spines['top'].set_visible(False)
        right.spines['top'].set_visible(False)
    fig.suptitle(f'PCA of non-overlapping {block_size}-trial response averages', fontsize=21, y=.97)
    fig.text(.5, .91, 'December 10 · Separate PCA per trial family · Normalized concatenated onset + offset responses', ha='center', fontsize=11)
    fig.text(.5, .03, 'Blue bars: individual-PC variance. Orange line: cumulative variance. 20-ms bins; no temporal smoothing.', ha='center', fontsize=11)
    path = output / 'five_trial_pca_variance.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)


def plot_associations(results, output, block_size):
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    fig.subplots_adjust(left=.19, right=.90, bottom=.14, top=.86, hspace=.35, wspace=.40)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#cccccc')
    for index, (ax, (family, variance, table, _, _)) in enumerate(zip(axes.ravel(), results)):
        matrix = table.pivot(index='feature', columns='pc', values='correlation').reindex(FEATURES).to_numpy()
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, aspect='auto')
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                ax.text(col, row, f'{value:.2f}' if np.isfinite(value) else '—', ha='center', va='center',
                        fontsize=8, color='white' if abs(value) > .55 else 'black')
        ax.axhline(2.5, color='black', lw=1.3)
        ax.set(xticks=np.arange(len(variance)), xticklabels=np.arange(1, len(variance)+1),
               yticks=np.arange(len(FEATURES)), yticklabels=FEATURES if index % 2 == 0 else [],
               xlabel='PC', title=family.replace('_', ' · ').upper())
    fig.colorbar(im, cax=fig.add_axes([.925, .28, .012, .42]), label='Correlation with PC score')
    fig.suptitle('Features associated with five-trial PCA scores', fontsize=23, y=.97)
    fig.text(.5, .915, 'Top three rows: between neurons · Remaining rows: changes within neurons', ha='center', fontsize=13)
    fig.text(.5, .045, 'Categorical comparisons use neuron-mean scores; cell-type contrasts adjust for CP/ACB.\n'
             'Numerical features and PC scores are centered within each neuron. Associations are descriptive, not independent effects or significance tests.\n'
             'Positive categorical values: CP, D1, or tagged have higher scores. PC signs are arbitrary; axes differ across families.',
             ha='center', fontsize=11, linespacing=1.5)
    path = output / 'five_trial_pca_feature_associations.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)


def variance_components(cfg):
    """Partition observed variation on the existing axes using neuron-specific means."""
    output = resolve(cfg.output)
    rows, summaries = [], []
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.13, top=.82, hspace=.43, wspace=.20)
    for ax, family in zip(axes.ravel(), FAMILIES):
        with np.load(output / 'cache' / f'{family}_pca.npz') as data:
            x, components = data['normalized_vectors'], data['components']
            ids = data['unit_id']
            global_mean = x.mean(axis=0)
            np.testing.assert_allclose(global_mean, data['mean'], atol=1e-12)
            neuron_mean = np.empty_like(x)
            for unit in np.unique(ids):
                selected = ids == unit
                neuron_mean[selected] = x[selected].mean(axis=0)
            residuals = {'Total': x-global_mean, 'Within neuron': x-neuron_mean,
                         'Between neurons': neuron_mean-global_mean}
            energy, projected = {}, {}
            with threadpool_limits(limits=4):
                for label, residual in residuals.items():
                    energy[label] = np.square(residual).sum()
                    projected[label] = np.square(residual @ components.T).sum(axis=0)
                    np.testing.assert_allclose(projected[label].sum(), energy[label], rtol=1e-10)
            np.testing.assert_allclose(energy['Total'], energy['Within neuron']+energy['Between neurons'], rtol=1e-10)
            np.testing.assert_allclose(projected['Total'], projected['Within neuron']+projected['Between neurons'], atol=1e-10)
            fractions = {label: projected[label]/energy[label] for label in residuals}
            np.testing.assert_allclose(fractions['Total'], data['explained_variance_ratio'], atol=1e-10)
        for pc in range(len(components)):
            rows.append(dict(condition=family, pc=pc+1,
                             total_variance_fraction=fractions['Total'][pc],
                             within_neuron_variance_fraction=fractions['Within neuron'][pc],
                             between_neuron_variance_fraction=fractions['Between neurons'][pc],
                             within_share_of_pc_variance=projected['Within neuron'][pc]/projected['Total'][pc]))
        count = min(int(cfg.display_pcs), len(components))
        best = int(np.argmax(fractions['Within neuron']))
        summary = dict(condition=family, within_share_of_total=energy['Within neuron']/energy['Total'],
                       best_within_pc=best+1, best_within_fraction=fractions['Within neuron'][best],
                       pc1_within_fraction=fractions['Within neuron'][0],
                       first10_within_fraction=fractions['Within neuron'][:10].sum())
        summaries.append(summary)
        pcs = np.arange(1, count+1)
        for offset, (label, color) in enumerate(zip(residuals, ['#365d81', '#dc8a28', '#769572'])):
            ax.bar(pcs+(offset-1)*.25, fractions[label][:count], width=.25, color=color, label=label)
        ax.set(xticks=pcs, xlabel='Existing PC', title=family.replace('_', ' · ').upper())
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        print(f'{family}: within={summary["within_share_of_total"]:.1%} of total; '
              f'best within PC={best+1} ({summary["best_within_fraction"]:.1%}); '
              f'PC1 within={summary["pc1_within_fraction"]:.1%}; '
              f'PC1–10 within={summary["first10_within_fraction"]:.1%}', flush=True)
    fig.supylabel('Fraction of the indicated variance captured', x=.015)
    fig.suptitle('What variation do the existing PCs capture?', fontsize=22, y=.98)
    fig.text(.5, .925, 'December 10 · Five-trial blocks · Separate PCA per trial family · No refitting', ha='center', fontsize=12)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .90), ncol=3, frameon=False)
    fig.text(.5, .035, 'Each color uses its own total variance as denominator. Within: deviations from each neuron’s mean response vector.\n'
             'Between: differences between neuron means, weighted by valid block count. Observed variance includes sampling noise.',
             ha='center', fontsize=10, linespacing=1.5)
    path = output / 'five_trial_pca_variance_components.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'pc_variance_components.csv', index=False)
    pd.DataFrame(summaries).to_csv(output / 'variance_component_summary.csv', index=False)
    print(path, flush=True)
