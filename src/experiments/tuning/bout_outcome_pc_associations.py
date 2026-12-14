"""Descriptive within-neuron associations of fixed outcome PC1 scores."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve


FEATURES = [
    ('baseline_hz', 'Own baseline firing rate'),
    ('response_rate_hz', 'Own response firing rate'),
    ('signed_change_hz', 'Signed change from baseline'),
    ('response_rms_hz', 'Response magnitude (RMS)'),
    ('population_rate_hz', 'Other neurons’ response rate'),
    ('population_baseline_hz', 'Other neurons’ baseline rate'),
    ('bout_duration_s', 'Bout duration'),
    ('recording_min', 'Recording time'),
    ('left_choice_fraction', 'Fraction of left choices'),
]


def pearson(x, y):
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[keep], np.asarray(y)[keep]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def run(cfg, bin_size_ms):
    source = resolve(cfg.output) / f'outcome_within_neuron_pca_{bin_size_ms:g}ms'
    output = source / 'pc1_associations'
    output.mkdir(exist_ok=True)
    change_cfg = OmegaConf.load(resolve(cfg.change_config))
    previous = resolve(change_cfg.output)
    original_trials = pd.read_csv(previous / 'trials.csv')
    membership = pd.read_csv(source / 'trial_membership.csv')
    assert not membership.trial_index.duplicated().any()
    aligned_trials = membership.set_index('trial_index').reindex(original_trials.trial_index)
    np.testing.assert_allclose(aligned_trials.onset_s, original_trials.onset_s)
    duration = aligned_trials.duration_s.to_numpy()
    assert np.isfinite(duration).all()
    saved_scores = pd.read_csv(source / 'block_pc_scores.csv')
    ids = pd.read_csv(source / 'row_order.csv').sort_values('row_rank').unit_id.to_numpy()
    with np.load(previous / 'cache/response_change.npz') as cached:
        lookup = pd.Index(cached['unit_ids']).get_indexer(ids)
        assert (lookup >= 0).all()
        baseline = cached['baseline_hz'][:, lookup]
        delta = cached['baseline_relative_response_hz'][:, lookup]
        times = cached['response_times_s']
        use = (times >= 0) & (times < 3)
        response_rate = delta[:, :, use].mean(axis=-1)+baseline
    assert np.isfinite(baseline).all() and response_rate.min() >= -1e-9
    tables, associations, diagnostics, summaries = [], [], [], []
    for outcome in ['reward', 'omission']:
        table = saved_scores.loc[saved_scores.outcome.eq(outcome)].copy().reset_index(drop=True)
        fit_trials = membership.loc[membership.outcome.eq(outcome) & membership.fit_block_id.notna()]
        assert not fit_trials.trial_index.duplicated().any()
        block_groups = list(fit_trials.groupby('fit_block_id', sort=True))
        indices = np.stack([pd.Index(original_trials.trial_index).get_indexer(part.trial_index)
                            for _, part in block_groups])
        assert (indices >= 0).all() and indices.shape[1] == int(cfg.block_trials)
        np.testing.assert_array_equal(np.array([key for key, _ in block_groups]), np.arange(1, len(indices)+1))
        block_baseline = baseline[indices].mean(axis=1)
        block_rate = response_rate[indices].mean(axis=1)
        block_index = table.block_id.to_numpy()-1
        unit_index = pd.Index(ids).get_indexer(table.unit_id)
        assert (unit_index >= 0).all()
        table['baseline_hz'] = block_baseline[block_index, unit_index]
        table['response_rate_hz'] = block_rate[block_index, unit_index]
        table['signed_change_hz'] = table.response_rate_hz-table.baseline_hz
        # Excluding the target neuron prevents its own rate from entering its population predictor.
        table['population_rate_hz'] = (block_rate.sum(axis=1)[block_index]-table.response_rate_hz)/(len(ids)-1)
        table['population_baseline_hz'] = (block_baseline.sum(axis=1)[block_index]-table.baseline_hz)/(len(ids)-1)
        for name, values in [
                ('bout_duration_s', duration),
                ('recording_min', original_trials.onset_s.to_numpy()/60),
                ('left_choice_fraction', original_trials.condition.str.startswith('left_').to_numpy(dtype=float))]:
            table[name] = values[indices].mean(axis=1)[block_index]
        with np.load(source / 'cache' / f'{outcome}_pca.npz') as model:
            np.testing.assert_array_equal(model['neuron_ids'], ids)
            np.testing.assert_array_equal(model['unit_id'], table.unit_id)
            np.testing.assert_array_equal(model['block_id'], table.block_id)
            x = model['normalized_vectors']
            reconstructed_score = (x-model['neuron_means'][unit_index]-model['mean']) @ model['components'][0]
            np.testing.assert_allclose(reconstructed_score, table.pc1, atol=1e-10)
            onset_n, offset_n = len(model['onset_times_s']), len(model['offset_times_s'])
            weights = np.r_[np.full(onset_n, np.sqrt(onset_n)), np.full(offset_n, np.sqrt(offset_n))]
            observed = x*table.response_magnitude_hz.to_numpy()[:, None]*weights
            post_onset = (model['onset_times_s'] >= 0) & (model['onset_times_s'] < 3)
            np.testing.assert_allclose(observed[:, :onset_n][:, post_onset].mean(axis=1), table.signed_change_hz, atol=1e-8)
            rms = np.sqrt((np.square(observed[:, :onset_n]).mean(axis=1)+
                           np.square(observed[:, onset_n:]).mean(axis=1))/2)
            np.testing.assert_allclose(rms, table.response_magnitude_hz/np.sqrt(2), atol=1e-10)
            table['response_rms_hz'] = rms
            # A constant Hz offset in both alignments has this unit direction in weighted vector space.
            constant = np.r_[np.ones(onset_n)/np.sqrt(onset_n), np.ones(offset_n)/np.sqrt(offset_n)]/np.sqrt(2)
            table['normalized_uniform_level'] = x @ constant
            alignment = float(model['components'][0] @ constant)
            diagnostics.append(dict(outcome=outcome, pc1_cosine_with_uniform_shift=alignment,
                                    pc1_direction_energy_uniform_shift=alignment**2,
                                    pc1_variance=float(model['explained_variance_ratio'][0])))
        assert table.unit_id.nunique() == len(ids)
        for feature, _ in FEATURES + [('normalized_uniform_level', 'Normalized uniform response level')]:
            correlations = []
            for uid, neuron in table.groupby('unit_id'):
                value = pearson(neuron.pc1.to_numpy(), neuron[feature].to_numpy())
                associations.append(dict(outcome=outcome, unit_id=uid, feature=feature,
                                         pearson_r=value, n_blocks=len(neuron)))
                correlations.append(value)
            correlations = np.asarray(correlations)
            finite = correlations[np.isfinite(correlations)]
            centered = table[['pc1', feature]]-table.groupby('unit_id')[['pc1', feature]].transform('mean')
            summaries.append(dict(outcome=outcome, feature=feature, n_neurons=len(finite),
                                  median_r=np.median(finite), q25_r=np.quantile(finite, .25),
                                  q75_r=np.quantile(finite, .75),
                                  pooled_within_r=pearson(centered.pc1.to_numpy(), centered[feature].to_numpy())))
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(output / 'block_features.csv', index=False)
    per_neuron = pd.DataFrame(associations)
    summary = pd.DataFrame(summaries)
    per_neuron.to_csv(output / 'per_neuron_correlations.csv', index=False)
    summary.to_csv(output / 'association_summary.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output / 'pc1_direction_diagnostics.csv', index=False)
    plot_associations(per_neuron, summary, output)
    print(summary.pivot(index='feature', columns='outcome', values='median_r').round(3).to_string())
    print(pd.DataFrame(diagnostics).round(4).to_string(index=False))


def plot_associations(per_neuron, summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), sharey=True)
    fig.subplots_adjust(left=.25, right=.92, top=.83, bottom=.18, wspace=.23)
    random = np.random.default_rng(42)
    for ax, outcome, color in zip(axes, ['reward', 'omission'], ['#365d81', '#9b6742']):
        for row, (feature, _) in enumerate(FEATURES):
            values = per_neuron.loc[per_neuron.outcome.eq(outcome) & per_neuron.feature.eq(feature), 'pearson_r'].dropna()
            entry = summary.loc[summary.outcome.eq(outcome) & summary.feature.eq(feature)].iloc[0]
            ax.scatter(values, row+random.uniform(-.15, .15, len(values)), s=10, color=color, alpha=.25, edgecolors='none')
            ax.plot([entry.q25_r, entry.q75_r], [row, row], color=color, lw=4, solid_capstyle='round')
            ax.plot(entry.median_r, row, 'o', color=color, ms=7, mec='white', mew=.7)
            ax.text(1.04, row, f'{entry.median_r:+.2f}', ha='left', va='center', fontsize=11,
                    transform=ax.get_yaxis_transform())
        ax.axvline(0, color='#aaaaaa', lw=.8, zorder=0)
        ax.set(xlim=(-1, 1), ylim=(len(FEATURES)-.5, -.5), xticks=[-1, -.5, 0, .5, 1],
               yticks=np.arange(len(FEATURES)), xlabel='Within-neuron Pearson r with PC1', title=outcome.title())
        ax.set_yticklabels([label for _, label in FEATURES], fontsize=11)
        ax.set_title(outcome.title(), fontsize=18, pad=15)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.text(1.04, 1.01, 'Median', transform=ax.transAxes, fontsize=10)
    fig.suptitle('What is PC1 associated with?', fontsize=23, y=.97)
    fig.text(.5, .90, 'One dot per neuron · Large dot: median · Thick line: middle 50% of neurons', ha='center', fontsize=12)
    fig.text(.5, .055, 'Non-overlapping five-trial blocks; separate correlations within each neuron. '
             'Baseline: −2 to −0.5 s before onset; response rate: 0–3 s after onset.\n'
             'RMS magnitude uses both full alignment windows. Population rates exclude the target neuron.\n'
             'Descriptive associations from the same data used to fit PCA; predictors are not independently controlled.',
             ha='center', fontsize=10, linespacing=1.5)
    path = output / 'reward_omission_pc1_associations.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(path, flush=True)
