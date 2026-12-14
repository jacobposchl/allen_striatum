"""Compare left/right PCA loadings in concatenated onset/offset feature space."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.data.io import resolve


def plot_group_composition(cfg):
    """Describe annotations of the exact saved PC-score groups, without refitting."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    base = resolve(cfg.output)
    output = base / 'pca_axis_similarity'
    groups = pd.read_csv(output / 'reward_omission_pc_score_groups.csv')
    metadata = pd.read_csv(base / 'response_metadata.csv')
    joined = groups.merge(metadata[['unit_id', 'condition', 'region', 'cell_type']],
                          on=['unit_id', 'condition'], how='left', validate='many_to_one')
    assert len(joined) == len(groups) and joined[['region', 'cell_type']].notna().all().all()
    assert not joined.duplicated(['outcome', 'pc', 'unit_id', 'condition']).any()
    assert set(joined.region) <= {'CP', 'ACB'}
    assert set(joined.cell_type) <= {'D1', 'D2', 'Unlabeled'}
    palettes = [('region', [('CP', 'CP', '#c99419'), ('ACB', 'ACB', '#334b62')]),
                ('cell_type', [('D1', 'D1', '#7b3294'), ('D2', 'D2', '#008837'),
                               ('Unlabeled', 'Untagged', '#bdbdbd')])]
    rows = []
    for outcome in ['reward', 'omission']:
        data = joined.loc[joined.outcome.eq(outcome)]
        fig, axes = plt.subplots(4, 2, figsize=(11, 12), sharey=True)
        fig.subplots_adjust(left=.10, right=.98, top=.86, bottom=.1, hspace=.52, wspace=.22)
        for pc in range(1, 5):
            selected = data.loc[data.pc.eq(pc)]
            totals = selected.groupby('score_group').size().reindex(range(1, 6))
            assert totals.notna().all() and totals.min() > 0
            for column, (field, categories) in enumerate(palettes):
                ax = axes[pc-1, column]
                bottom = np.zeros(5)
                for value, label, color in categories:
                    counts = selected.loc[selected[field].eq(value)].groupby('score_group').size().reindex(range(1, 6), fill_value=0)
                    fraction = counts.to_numpy() / totals.to_numpy()
                    ax.bar(np.arange(1, 6), fraction, bottom=bottom, width=.7,
                           color=color, edgecolor='white', linewidth=.6)
                    for k in range(5):
                        if fraction[k] >= .06:
                            ax.text(k+1, bottom[k]+fraction[k]/2, str(counts.iloc[k]),
                                    ha='center', va='center', fontsize=9,
                                    color='black' if value in ['CP', 'Unlabeled'] else 'white')
                        rows.append(dict(outcome=outcome, pc=pc, score_group=k+1,
                                         annotation=field, category=label, n_responses=int(counts.iloc[k]),
                                         total_responses=int(totals.iloc[k]), proportion=fraction[k],
                                         n_unique_neurons=selected.loc[selected.score_group.eq(k+1) & selected[field].eq(value), 'unit_id'].nunique()))
                    bottom += fraction
                np.testing.assert_allclose(bottom, 1)
                for k, n in enumerate(totals):
                    ax.text(k+1, 1.025, f'n={n}', ha='center', va='bottom', fontsize=9)
                ax.set(xticks=np.arange(1, 6), xticklabels=['Q1\nLow', 'Q2', 'Q3', 'Q4', 'Q5\nHigh'],
                       ylim=(0, 1.14), yticks=[0, .5, 1], title=f'PC{pc}')
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                if column == 0:
                    ax.set_ylabel('Responses in group')
                ax.spines[['top', 'right']].set_visible(False)
        for column, (field, categories) in enumerate(palettes):
            pos = axes[0, column].get_position()
            center = (pos.x0+pos.x1)/2
            fig.text(center, .91, 'Anatomical region' if field == 'region' else 'Cell type', ha='center', fontsize=15)
            fig.legend(handles=[Patch(facecolor=color, label=label) for _, label, color in categories],
                       loc='center', bbox_to_anchor=(center, .885), ncol=len(categories), frameon=False, fontsize=10)
        fig.suptitle(f'{outcome.title()} · Composition across PC-score groups', fontsize=20, y=.975)
        fig.text(.5, .94, 'December 10 · Left + right pooled · Same groups as the firing-rate curves', ha='center', fontsize=11)
        fig.text(.5, .035, 'Q1–Q5: low → high PC scores. Bars show percentages; numbers show response counts.\n'
                 'One entry = one neuron × trial family; a neuron can contribute both a left and a right response.',
                 ha='center', fontsize=10)
        path = output / f'{outcome}_pc_group_composition.png'
        fig.savefig(path, dpi=180)
        plt.close(fig)
        print(path, flush=True)
    pd.DataFrame(rows).to_csv(output / 'pc_group_annotation_composition.csv', index=False)


def compare_outcomes(cfg, shapes=False):
    """Compare the exact pooled-choice outcome fits used in the overview."""
    base = resolve(cfg.output)
    metadata = pd.read_csv(base / 'response_metadata.csv')
    with np.load(base / 'cache/onset_offset_response_vectors.npz') as cached:
        vectors = cached['normalized']
        onset_times = cached['onset_times_s']
        offset_times = cached['offset_times_s']
        np.testing.assert_array_equal(cached['unit_id'], metadata.unit_id)
        np.testing.assert_array_equal(cached['condition'], metadata.condition)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    previous = pd.read_csv(base / 'outcome_pca_explained_variance.csv')
    models, counts = {}, {}
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for outcome in ['reward', 'omission']:
            selected = metadata.condition.isin([f'left_{outcome}', f'right_{outcome}']).to_numpy()
            models[outcome] = PCA(svd_solver='full').fit(vectors[selected])
            counts[outcome] = selected.sum()
            np.testing.assert_allclose(models[outcome].explained_variance_ratio_,
                                       previous.loc[previous.outcome.eq(outcome), 'explained_variance_ratio'],
                                       atol=1e-12)
    if shapes:
        plot_outcome_rates(base, models, metadata, vectors, onset_times, offset_times)
        return
    reward, omission = [models[name].components_[:8] for name in ['reward', 'omission']]
    for axes in [reward, omission]:
        np.testing.assert_allclose(axes @ axes.T, np.eye(8), atol=1e-12)
    similarity = np.abs(reward @ omission.T)
    assert np.all((similarity >= 0) & (similarity <= 1 + 1e-12))
    output = base / 'pca_axis_similarity'
    output.mkdir(exist_ok=True)
    pd.DataFrame(similarity, index=pd.Index(np.arange(1, 9), name='reward_pc'),
                 columns=[f'omission_pc{i}' for i in range(1, 9)]).to_csv(
                     output / 'reward_omission_axis_similarity.csv')
    fig, ax = plt.subplots(figsize=(8, 7))
    fig.subplots_adjust(left=.12, right=.87, bottom=.1, top=.84)
    im = ax.imshow(similarity, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f'{similarity[i, j]:.2f}', ha='center', va='center', fontsize=11,
                    color='black' if similarity[i, j] > .6 else 'white')
    ax.set(xticks=np.arange(8), xticklabels=np.arange(1, 9),
           yticks=np.arange(8), yticklabels=np.arange(1, 9),
           xlabel='Omission PC', ylabel='Reward PC')
    fig.colorbar(im, ax=ax, fraction=.045, pad=.04, label='Absolute cosine similarity')
    fig.suptitle('Reward versus omission · PCA axis similarity', fontsize=18, y=.97)
    fig.text(.5, .91, 'Normalized concatenated onset + offset responses · Left + right pooled\n'
             f'Reward: {counts["reward"]} responses · Omission: {counts["omission"]} responses',
             ha='center', va='top', fontsize=10)
    path = output / 'reward_omission_pca_axis_similarity.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
    print('Same-index PC similarities:', np.round(np.diag(similarity), 3), flush=True)
    for i in range(3):
        j = similarity[i].argmax()
        print(f'Reward PC{i+1} best match: omission PC{j+1}, |cos|={similarity[i,j]:.3f}', flush=True)


def plot_outcome_rates(base, models, metadata, vectors, onset_times, offset_times):
    """Average baseline-subtracted observed Hz within five PC-score rank groups."""
    with np.load(base / 'cache/onset_offset_response_vectors.npz') as cached:
        rates = [cached['onset_delta_hz'], cached['offset_delta_hz']]
    for rate in rates:
        assert np.isfinite(rate).all()
        assert (rate + metadata.baseline_hz.to_numpy()[:, None]).min() >= -1e-10
    fig, axes = plt.subplots(4, 4, figsize=(16, 11), sharey=True, sharex='col')
    fig.subplots_adjust(left=.075, right=.985, bottom=.12, top=.83, hspace=.48, wspace=.22)
    colors = plt.get_cmap('viridis')(np.linspace(.05, .9, 5))
    rows, members = [], []
    minimum, maximum = 0, 0
    for group, (outcome, model) in enumerate(models.items()):
        indices = np.flatnonzero(metadata.condition.isin([f'left_{outcome}', f'right_{outcome}']))
        scores = model.transform(vectors[indices])
        for pc in range(4):
            groups = np.array_split(np.argsort(scores[:, pc], kind='stable'), 5)
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(indices)))
            for quintile, local in enumerate(groups, start=1):
                members.extend(dict(outcome=outcome, pc=pc+1, score_group=quintile,
                                    unit_id=metadata.iloc[i].unit_id, condition=metadata.iloc[i].condition,
                                    pc_score=scores[j, pc]) for i, j in zip(indices[local], local))
            for block, (alignment, times) in enumerate([('onset', onset_times), ('offset', offset_times)]):
                ax = axes[pc, 2*group+block]
                for quintile, (local, color) in enumerate(zip(groups, colors), start=1):
                    values = rates[block][indices[local]].mean(axis=0)
                    maximum = max(maximum, values.max())
                    minimum = min(minimum, values.min())
                    label = f'Q{quintile}' + (' · lowest scores' if quintile == 1 else ' · highest scores' if quintile == 5 else '')
                    ax.plot(times, values, color=color, lw=1.5, label=label)
                    rows.extend(dict(outcome=outcome, pc=pc+1, score_group=quintile,
                                     n_responses=len(local), alignment=alignment,
                                     time_s=t, mean_delta_firing_rate_hz=value)
                                for t, value in zip(times, values))
                ax.axvline(0, color='#555555', lw=1, ls='--')
                ax.axhline(0, color='#999999', lw=.8)
                half_bin = np.diff(times).mean()/2
                ax.set(xlim=(times[0]-half_bin, times[-1]+half_bin),
                       title=f'PC{pc+1} · {alignment.title()}' +
                       (f' · {model.explained_variance_ratio_[pc]:.1%}' if block == 0 else ''))
                if group == 0 and block == 0:
                    ax.set_ylabel('Δ firing rate (Hz)')
                if pc == 3:
                    ax.set_xlabel(f'Time from bout {alignment} (s)')
                ax.spines[['top', 'right']].set_visible(False)
    padding = .06 * (maximum - minimum)
    axes[0, 0].set_ylim(minimum - padding, maximum + padding)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .035), ncol=5, frameon=False)
    fig.suptitle('Baseline-relative firing rates along the first four PCs', fontsize=22, y=.98)
    fig.text(.5, .935, 'December 10 · Five groups from low to high PC scores · Left + right pooled within outcome',
             ha='center', va='top', fontsize=12)
    for group, label in enumerate(['Reward', 'Omission']):
        left = axes[0, 2*group].get_position().x0
        right = axes[0, 2*group+1].get_position().x1
        fig.text((left+right)/2, .88, label, ha='center', fontsize=18)
    fig.text(.5, .015, 'Baseline: −2 to −0.5 s before onset, subtracted from each response before averaging. Same baseline for onset and offset. No smoothing.',
             ha='center', fontsize=10)
    output = base / 'pca_axis_similarity'
    output.mkdir(exist_ok=True)
    path = output / 'reward_omission_pc_baseline_relative_rates.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / 'reward_omission_pc_baseline_relative_rates.csv', index=False)
    member_table = pd.DataFrame(members)
    previous_groups = output / 'reward_omission_pc_score_groups.csv'
    if previous_groups.exists():
        pd.testing.assert_frame_equal(member_table, pd.read_csv(previous_groups), check_exact=False)
    member_table.to_csv(previous_groups, index=False)
    print(path, flush=True)


def run(cfg):
    base = resolve(cfg.output)
    metadata = pd.read_csv(base / 'response_metadata.csv')
    with np.load(base / 'cache/onset_offset_response_vectors.npz') as cached:
        vectors = cached['normalized']
        np.testing.assert_array_equal(cached['unit_id'], metadata.unit_id)
        np.testing.assert_array_equal(cached['condition'], metadata.condition)
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1)
    assert not metadata.duplicated(['condition', 'unit_id']).any()
    output = base / 'pca_axis_similarity'
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.subplots_adjust(left=.09, right=.9, bottom=.08, top=.86, hspace=.38, wspace=.32)
    axis_rows, space_rows, variance_rows, member_rows = [], [], [], []
    for column, outcome in enumerate(['reward', 'omission']):
        indices = [metadata.loc[metadata.condition.eq(f'{side}_{outcome}')]
                   .reset_index().set_index('unit_id')['index'] for side in ['left', 'right']]
        common = np.intersect1d(indices[0].index, indices[1].index)
        assert len(common) > 8
        models = []
        with threadpool_limits(limits=int(cfg.cpu_threads)):
            for side, index in zip(['left', 'right'], indices):
                model = PCA(svd_solver='full').fit(vectors[index.loc[common].to_numpy()])
                models.append(model)
                variance_rows.extend(dict(outcome=outcome, choice=side, pc=i+1,
                                          variance_explained=value, n_neurons=len(common))
                                     for i, value in enumerate(model.explained_variance_ratio_))
        member_rows.extend(dict(outcome=outcome, unit_id=unit) for unit in common)
        left, right = [model.components_[:8] for model in models]
        np.testing.assert_allclose(left @ left.T, np.eye(8), atol=1e-12)
        np.testing.assert_allclose(right @ right.T, np.eye(8), atol=1e-12)
        similarity = np.abs(left @ right.T)
        axis_rows.extend(dict(outcome=outcome, left_pc=i+1, right_pc=j+1,
                              absolute_cosine=similarity[i, j])
                         for i in range(8) for j in range(8))
        ax = axes[0, column]
        heatmap = ax.imshow(similarity, vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f'{similarity[i, j]:.2f}', ha='center', va='center',
                        fontsize=8, color='black' if similarity[i, j] > .6 else 'white')
        ax.set(xticks=np.arange(8), xticklabels=np.arange(1, 9),
               yticks=np.arange(8), yticklabels=np.arange(1, 9),
               xlabel='Right PC', ylabel='Left PC',
               title=f'{outcome.title()} · {len(common)} matched neurons')
        overlaps = []
        for k in range(1, 9):
            singular = np.linalg.svd(left[:k] @ right[:k].T, compute_uv=False)
            overlap = np.mean(singular**2)
            assert -.000001 <= overlap <= 1.000001
            overlaps.append(overlap)
            space_rows.append(dict(outcome=outcome, n_pcs=k, mean_squared_cosine=overlap,
                                   smallest_principal_angle_deg=np.degrees(np.arccos(np.clip(singular.max(), 0, 1))),
                                   largest_principal_angle_deg=np.degrees(np.arccos(np.clip(singular.min(), 0, 1)))))
        np.testing.assert_allclose(overlaps[0], similarity[0, 0]**2)
        ax = axes[1, column]
        ax.plot(np.arange(1, 9), overlaps, 'o-', color='#365d81', lw=2)
        ax.set(xlim=(.7, 8.3), ylim=(0, 1.03), xticks=np.arange(1, 9),
               xlabel='Number of leading PCs', ylabel='Subspace overlap',
               title='Shared space, allowing axes to rotate')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        print(f'{outcome}: N={len(common)}; PC1 |cos|={similarity[0, 0]:.3f}; '
              f'PC1–3 overlap={overlaps[2]:.3f}; PC1–8 overlap={overlaps[7]:.3f}', flush=True)
    color_axis = fig.add_axes([.925, .53, .018, .3])
    fig.colorbar(heatmap, cax=color_axis, label='Absolute cosine similarity')
    fig.suptitle('Left versus right · PCA axis similarity', fontsize=21, y=.97)
    fig.text(.5, .925, 'December 10 · Normalized concatenated onset + offset responses\n'
             'Separate PCA fits; same neurons within each outcome comparison', ha='center', va='top', fontsize=12)
    fig.text(.5, .015, 'Subspace overlap: mean squared cosine of principal angles (0 = orthogonal; 1 = identical spaces).',
             ha='center', fontsize=10)
    path = output / 'left_right_pca_axis_similarity.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    for name, rows in [('axis_similarity', axis_rows), ('subspace_overlap', space_rows),
                       ('variance_explained', variance_rows), ('matched_neurons', member_rows)]:
        pd.DataFrame(rows).to_csv(output / f'{name}.csv', index=False)
    print(path, flush=True)
