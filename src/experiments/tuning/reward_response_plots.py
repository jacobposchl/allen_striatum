"""Scientific figures of response heterogeneity and functional-group stability."""
import numpy as np
import pandas as pd

from src.experiments.tuning.reward_response_heterogeneity import FEATURES


LABELS = ['Positive RPE', 'Negative RPE\nmagnitude', 'Reward − omission',
          'Contra − ipsi\nrewarded', 'Contra − ipsi\nomission']


def rpe_sign_rates(source, units, window):
    """Average cached firing rates over strictly positive or negative fitted RPE trials."""
    from pathlib import Path
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(source/'config.yaml')
    trials = pd.read_csv(Path(cfg.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    trials = trials.loc[trials.window.eq(window)]
    result = units.copy()
    for side in ['ipsi', 'contra']:
        for sign in ['negative_rpe', 'positive_rpe']:
            result[f'{side}_{sign}_rate_hz'] = np.nan
    for recording, group in result.groupby('recording_id'):
        local = trials.loc[trials.recording_id.eq(recording)]
        with np.load(source/'cache'/f'{recording}_{window}.npz') as cache:
            np.testing.assert_array_equal(local.stored_trial_index, cache['stored_trial_index'])
            indices = pd.Index(cache['source_unit_row']).get_indexer(group.source_unit_row)
            if (indices < 0).any():
                raise ValueError('Missing neuron in cached responses')
            responses = cache['response_hz'][:, indices]
        for hemisphere in group.hemisphere.unique():
            if hemisphere not in ['Left', 'Right']:
                raise ValueError('Unknown hemisphere')
            selected = group.hemisphere.eq(hemisphere).to_numpy()
            ipsi = local.animal_response.eq(0 if hemisphere == 'Left' else 1).to_numpy()
            for side, side_mask in [('ipsi', ipsi), ('contra', ~ipsi)]:
                for sign, column in [('negative_rpe', 'negative_rpe_magnitude'), ('positive_rpe', 'positive_rpe')]:
                    mask = side_mask & local[column].gt(0).to_numpy()
                    if not mask.any():
                        raise ValueError('No trials supporting an RPE sign')
                    result.loc[group.index[selected], f'{side}_{sign}_rate_hz'] = responses[mask][:, selected].mean(axis=0)
                    result.loc[group.index[selected], f'{side}_{sign}_trials'] = int(mask.sum())
    zero = trials.positive_rpe.eq(0) & trials.negative_rpe_magnitude.eq(0)
    print(f'Excluded {zero.sum()} exactly zero-RPE trials of {len(trials)} total trials.', flush=True)
    return result


def plot_reward_omission_rates(source, window='0_1s', rpe_sign=False):
    """Raw outcome firing rates for every CP/ACB unit, including constant units."""
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source = Path(source).resolve()
    scores = pd.read_csv(source/'neuron_response_scores.csv')
    scores = scores.loc[scores.window.eq(window)].copy()
    units = pd.read_csv(source/'units.csv')
    keys = ['recording_id', 'source_unit_row']
    merged = units[keys+['ccf_acronym', 'hemisphere']].merge(scores, on=keys, how='outer',
                                            validate='one_to_one', indicator=True)
    if not merged['_merge'].eq('both').all() or not merged.ccf_acronym.isin(['CP', 'ACB']).all():
        raise ValueError('Expected complete matching responses for all CP/ACB units')
    if rpe_sign:
        merged = rpe_sign_rates(source, merged, window)
    outcomes = ['negative_rpe', 'positive_rpe'] if rpe_sign else ['omission', 'reward']
    labels = ['negative-RPE', 'positive-RPE'] if rpe_sign else ['omission', 'rewarded']
    fields = [f'{side}_{outcome}_rate_hz' for side in ['ipsi', 'contra'] for outcome in outcomes]
    values = merged[fields].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or not len(merged):
        raise ValueError('Expected finite, nonnegative firing rates for every neuron')
    output = source/('rpe_sign_rates' if rpe_sign else 'reward_omission_rates')
    output.mkdir(exist_ok=True)
    if rpe_sign:
        counts = [f'{side}_{outcome}_trials' for side in ['ipsi', 'contra'] for outcome in outcomes]
        merged[keys+['ccf_acronym', 'hemisphere']+fields+counts].to_csv(output/f'neuron_rates_{window}.csv', index=False)
    recordings = sorted(merged.recording_id.unique())
    palette = dict(zip(recordings, plt.get_cmap('tab20').colors))
    if len(recordings) > len(palette):
        raise ValueError('Not enough colors for recordings')
    upper = max(10, np.ceil(values.max()/10)*10)
    points = merged.iloc[np.random.default_rng(0).permutation(len(merged))]
    for side, label in [('ipsi', 'Ipsilateral'), ('contra', 'Contralateral')]:
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.subplots_adjust(left=.09, right=.69, bottom=.10, top=.90)
        inset = ax.inset_axes([1.08, .03, .40, .40])
        x, y = [f'{side}_{outcome}_rate_hz' for outcome in outcomes]
        for recording in recordings:
            group = points.loc[points.recording_id.eq(recording)]
            animal, date = recording.split('_')[:2]
            ax.scatter(group[x], group[y], color=palette[recording], s=16, alpha=.65,
                       edgecolors='none', label=f'{animal} · {date} ({len(group)})')
        inset.scatter(points[x], points[y], c=points.recording_id.map(palette),
                      s=7, alpha=.45, edgecolors='none')
        for axis, limit in [(ax, upper), (inset, 10)]:
            axis.plot([0, limit], [0, limit], '--', color='#555555', lw=.9, zorder=0)
            axis.set(xlim=(0, limit), ylim=(0, limit), aspect='equal')
            axis.spines[['top', 'right']].set_visible(False)
        inset.set_title('0–10 Hz', fontsize=10)
        inset.set_xticks([0, 5, 10])
        inset.set_yticks([0, 5, 10])
        inset.tick_params(labelsize=8)
        ax.set(xlabel=f'Mean firing rate on {labels[0]} trials (Hz)',
               ylabel=f'Mean firing rate on {labels[1]} trials (Hz)',
               title=f'{label} · {window.replace("_", "–")} after outcome')
        ax.legend(title='Animal · recording date (neurons)', bbox_to_anchor=(1.03, 1), loc='upper left',
                  frameon=False, fontsize=8.5, title_fontsize=9, markerscale=1.3)
        comparison = 'positive_vs_negative_rpe' if rpe_sign else 'reward_vs_omission'
        path = output/f'{side}_{comparison}_{window}.png'
        fig.savefig(path, dpi=180, facecolor='white')
        plt.close(fig)
        print(f'{label}: {len(points)} units; mean {labels[0]} {points[x].mean():.3f} Hz, '
              f'mean {labels[1]} {points[y].mean():.3f} Hz; saved {path}', flush=True)
    print(f'Validated all {len(units)} CP/ACB units across {len(recordings)} recordings; no NuCLR or variance filtering.', flush=True)


def plot(cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    units = pd.read_csv(output/'units.csv')
    scores = pd.read_csv(output/'neuron_response_scores.csv')
    merged = scores.merge(units[['recording_id', 'source_unit_row', 'ccf_acronym', 'decoder_label']],
                          on=['recording_id', 'source_unit_row'], validate='many_to_one')
    primary = merged.loc[merged.window.eq('0_1s') & merged.eligible]
    colors = {'CP': '#357EB0', 'ACB': '#D77D2B'}
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for region, group in primary.groupby('ccf_acronym'):
        axes[0, 0].scatter(group.positive_rpe_sd, group.negative_rpe_magnitude_sd, s=9,
                           alpha=.35, color=colors[region], edgecolors='none', label=f'{region}: {len(group)} units')
        axes[0, 1].scatter(group.contra_minus_ipsi_reward_sd, group.contra_minus_ipsi_omission_sd,
                           s=9, alpha=.35, color=colors[region], edgecolors='none')
    axes[0, 0].set(title='Positive versus negative prediction-error tuning',
                   xlabel='Positive-RPE slope (response SD / unit error)',
                   ylabel='Negative-error magnitude slope (response SD / unit error)')
    axes[0, 0].legend(frameon=False, fontsize=9)
    ax = axes[0, 1]
    extent = np.nanmax(np.abs(primary[['contra_minus_ipsi_reward_sd', 'contra_minus_ipsi_omission_sd']]))*1.05
    ax.plot([-extent, extent], [-extent, extent], '--', color='grey', lw=.8)
    ax.set(title='Does side preference depend on outcome?',
           xlabel='Contra − ipsi on rewarded trials (response SD)',
           ylabel='Contra − ipsi on omission trials (response SD)',
           xlim=(-extent, extent), ylim=(-extent, extent))
    for ax in axes[0]:
        ax.axhline(0, color='grey', lw=.7)
        ax.axvline(0, color='grey', lw=.7)
    ax = axes[1, 0]
    data = [primary[feature+'_sd'].dropna().to_numpy() for feature in FEATURES]
    violins = ax.violinplot(data, positions=np.arange(5), showmedians=True, showextrema=False)
    for body in violins['bodies']:
        body.set_facecolor('#357EB0')
        body.set_alpha(.6)
    ax.axhline(0, color='grey', lw=.8)
    ax.set(xticks=np.arange(5), xticklabels=LABELS, title='Distribution of adjusted effects across units',
           ylabel='Effect in units of response SD')
    ax.tick_params(axis='x', labelsize=9)
    ax = axes[1, 1]
    for column, label, color in [('outcome_gain_cv_r2', 'Outcome + outcome × side', '#666666'),
                                  ('rpe_gain_cv_r2', 'RPE beyond outcome', '#C36E2F'),
                                  ('choice_gain_cv_r2', 'Side + side × outcome', '#387D66')]:
        values = np.sort(primary[column].dropna().to_numpy()*100)
        ax.plot(values, np.arange(1, len(values)+1)/len(values), color=color, lw=2,
                label=f'{label} (median {np.median(values):+.2f} pp)')
    ax.axvline(0, color='grey', lw=.8)
    ax.axhline(.5, color='grey', lw=.7, ls=':')
    ax.set_xscale('symlog', linthresh=1)
    ax.set(title='Which terms improve held-out prediction?', xlabel='Change in CV R² (percentage points; symlog)',
           ylabel='Fraction of units at or below this gain', ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Reward, prediction error and choice-side response heterogeneity', fontsize=19, y=.98)
    fig.text(.5, .935, f'{len(units):,} CP/ACB units · {units.decoder_label.eq("sua").sum():,} SUA + '
             f'{units.decoder_label.eq("mua").sum():,} MUA · all 11 sessions · no NuCLR selection or distances', ha='center', fontsize=11)
    fig.text(.07, .025, f'0–1 s after outcome; {len(primary):,} variable-response units shown ({len(units)-len(primary)} zero-variance units omitted). '
             'Models adjust for outcome, side, RPE,\n'
             'time, reaction time, licking and pre-cue firing. Positive negative-error slope = greater firing for more unexpected omissions.\n'
             'Positive side contrast = contralateral preference. '
             'Ridge penalty fixed at 10; five contiguous neural validation folds with trial gaps. A positive prediction gain alone is not a significance test.\n'
             'Response SD normalization compares modulation across different baseline rates; individual estimates can still be noisy.', fontsize=9, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.17, hspace=.40, wspace=.30)
    fig.savefig(output/'response_heterogeneity.png', dpi=180, facecolor='white')
    plt.close(fig)

    groups = pd.read_csv(output/'functional_response_groups.csv').sort_values('ward_order')
    plot_observed_choices(cfg, output, units, scores, groups)
    reliability = pd.read_csv(output/'feature_split_reliability.csv')
    stability = pd.read_csv(output/'clustering_split_stability.csv')
    references = pd.read_csv(output/'clustering_continuous_reference.csv')
    feature_names = [f'{feature}_{start:g}_{stop:g}s' for start, stop in cfg.response_windows for feature in FEATURES]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), gridspec_kw={'height_ratios': [1.5, 1]})
    ax = axes[0, 0]
    matrix = groups[[name+'_z' for name in feature_names]].to_numpy()
    image = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5, interpolation='nearest')
    ax.set(xticks=range(10), xticklabels=LABELS*2, ylabel='Unit in functional Ward order')
    ax.set_title(f'{len(groups):,} units ordered only by response features', pad=25)
    ax.tick_params(axis='x', labelrotation=75, labelsize=8)
    ax.axvline(4.5, color='black', lw=1)
    ax.text(.25, 1.01, '0–1 s', transform=ax.transAxes, ha='center', fontsize=9)
    ax.text(.75, 1.01, '1–2 s', transform=ax.transAxes, ha='center', fontsize=9)
    boundaries = np.flatnonzero(np.diff(groups.response_group.to_numpy()) != 0)+.5
    for boundary in boundaries:
        ax.axhline(boundary, color='black', lw=.6)
    fig.colorbar(image, ax=ax, fraction=.025, pad=.02, label='Feature z-score (color clipped at ±2.5)')
    ax = axes[0, 1]
    for i, (subset, color) in enumerate([('all', '#357EB0'), ('sua', '#C87730')]):
        g = reliability.loc[reliability.subset.eq(subset)].groupby('feature').spearman_rho.mean().reindex(feature_names)
        ax.barh(np.arange(10)+(i-.5)*.32, g, height=.32, color=color, label='All units' if subset == 'all' else 'Single units only')
    ax.set(yticks=np.arange(10), yticklabels=[label.replace('\n', ' ')+f' · {window}'
                                             for window in ['0–1 s', '1–2 s'] for label in LABELS],
           xlabel='Mean Spearman correlation across independent trial halves',
           title='Which response differences reproduce?', xlim=(-.1, 1))
    ax.axvline(0, color='grey', lw=.8)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9)
    ax.tick_params(axis='y', labelsize=8)
    ax = axes[1, 0]
    for profile, color, label in [('joint', '#357EB0', 'All response features'),
                                  ('outcome_side', '#C87730', 'Outcome + side only'),
                                  ('side_only', '#398566', 'Side only'), ('rpe_only', '#925CAA', 'RPE only')]:
        values = stability.loc[stability.subset.eq('all')&stability.profile.eq(profile)].groupby('clusters').adjusted_rand.agg(['mean', 'min', 'max'])
        ax.plot(values.index, values['mean'], 'o-', color=color, label=label)
        ax.fill_between(values.index, values['min'], values['max'], color=color, alpha=.12)
    observed_stability = pd.read_csv(output/'observed_response_cluster_stability.csv')
    values = observed_stability.loc[observed_stability.profile.eq('side_only')].groupby('clusters').adjusted_rand.agg(['mean', 'min', 'max'])
    ax.plot(values.index, values['mean'], 's--', color='#777777', label='Observed side (0–1 s)')
    ax.fill_between(values.index, values['min'], values['max'], color='#777777', alpha=.12)
    ax.axhline(0, color='grey', lw=.8)
    ax.set(xlabel='Number of response-based Ward groups', ylabel='Adjusted Rand index between trial halves',
           title='Do independently fitted groups agree?', ylim=(-.05, 1))
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1, 1]
    observed = references.loc[references.reference.eq('observed')]
    null = references.loc[references.reference.eq('gaussian')].groupby('clusters').silhouette.agg(['mean', 'min', 'max'])
    ax.plot(observed.clusters, observed.silhouette, 'o-', color='#357EB0', label='Observed response profiles')
    ax.plot(null.index, null['mean'], 'o--', color='#888888', label='Continuous Gaussian reference')
    ax.fill_between(null.index, null['min'], null['max'], color='#888888', alpha=.15)
    ax.set(xlabel='Number of response-based Ward groups', ylabel='Silhouette score', title='Are there distinct gaps between groups?')
    ax.legend(frameon=False, fontsize=9)
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Functional response structure, without embedding-based grouping', fontsize=19, y=.99)
    fig.text(.07, .02, f'Joint Ward grouping uses 10 standardized response coefficients; {len(units)-len(groups)} units with zero response variance in either window omitted. '
             'The four-group cut is descriptive.\n'
             'Reproducibility: 10 random splits of 20-trial blocks; curves show mean and full range, not confidence intervals. ARI: 0 ≈ chance, 1 = identical groups.\n'
             'Gaussian reference matches feature covariance and has no discrete populations. Its silhouette is a descriptive comparison, not a formal test.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.08, right=.98, top=.92, bottom=.13, hspace=.65, wspace=.60)
    fig.savefig(output/'functional_response_structure.png', dpi=180, facecolor='white')
    plt.close(fig)


def plot_observed_choices(cfg, output, units, scores, groups):
    """Separate observed condition responses from covariate-adjusted side effects."""
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from scipy.cluster.hierarchy import linkage, cut_tree
    from sklearn.metrics import adjusted_rand_score
    from pathlib import Path

    trials = pd.read_csv(Path(cfg.behavior_source)/'neural_trials.csv', float_precision='round_trip')
    trials = trials.loc[trials.window.eq('0_1s')]
    all_raw = []
    for name, session in trials.groupby('recording_id'):
        neurons = units.loc[units.recording_id.eq(name)]
        with np.load(output/'cache'/f'{name}_0_1s.npz') as saved:
            np.testing.assert_array_equal(saved['source_unit_row'], neurons.source_unit_row)
            np.testing.assert_array_equal(saved['stored_trial_index'], session.stored_trial_index)
            sd = saved['response_hz'].std(axis=0)
            sd[sd < 1e-10] = np.nan
            change = saved['response_hz']-saved['baseline_hz']
            half_values = np.empty((cfg.split_repeats, 2, len(neurons), 3))
            direction = np.where(neurons.hemisphere.eq('Left'), 1, -1)
            for repeat, mask in enumerate(saved['split_masks']):
                for half, keep in enumerate([mask, ~mask]):
                    means = {(side, reward): change[keep & session.animal_response.eq(side).to_numpy() &
                                                   session.rewarded.eq(reward).to_numpy()].mean(axis=0)
                             for side in [0, 1] for reward in [0, 1]}
                    half_values[repeat, half] = np.column_stack([
                        .5*(means[(0, 1)]+means[(1, 1)]-means[(0, 0)]-means[(1, 0)]),
                        direction*(means[(1, 1)]-means[(0, 1)]),
                        direction*(means[(1, 0)]-means[(0, 0)])])/sd[:, None]
            all_raw.append(half_values)
    raw = np.concatenate(all_raw, axis=2)
    with np.load(output/'cache/response_features.npz') as saved:
        adjusted = saved['halves'][:, :, :, 2:5]
        valid = np.isfinite(saved['features']).all(axis=1)
    assert valid.sum() == len(groups)
    rows = []
    labels = ['Reward − omission', 'Contra − ipsi: reward', 'Contra − ipsi: omission']
    for kind, values in [('observed', raw), ('adjusted', adjusted)]:
        for repeat in range(cfg.split_repeats):
            for feature, label in enumerate(labels):
                a, b = values[repeat, :, valid, feature].T
                rows.append(dict(method=kind, repeat=repeat, feature=label, neurons=int(valid.sum()),
                                 spearman_rho=spearmanr(a, b).statistic))
    reliability = pd.DataFrame(rows)
    reliability.to_csv(output/'observed_vs_adjusted_reliability.csv', index=False)
    full = units[['recording_id', 'source_unit_row']].merge(scores.loc[scores.window.eq('0_1s')],
                                                          on=['recording_id', 'source_unit_row'], validate='one_to_one')
    sd = full.response_sd_hz.to_numpy()
    sd[sd < 1e-10] = np.nan
    raw_features = np.column_stack([
        .5*(full.ipsi_reward_baseline_change_hz+full.contra_reward_baseline_change_hz-
            full.ipsi_omission_baseline_change_hz-full.contra_omission_baseline_change_hz),
        full.contra_reward_baseline_change_hz-full.ipsi_reward_baseline_change_hz,
        full.contra_omission_baseline_change_hz-full.ipsi_omission_baseline_change_hz])/sd[:, None]
    center, scale = raw_features[valid].mean(axis=0), raw_features[valid].std(axis=0)
    stability_rows, size_rows = [], []
    for profile, columns in [('outcome_side', [0, 1, 2]), ('side_only', [1, 2])]:
        tree = linkage(((raw_features[valid]-center)/scale)[:, columns], method='ward')
        cluster_assignments = cut_tree(tree, n_clusters=list(cfg.cluster_counts))
        for ci, count in enumerate(cfg.cluster_counts):
            size_rows.append(dict(profile=profile, clusters=count, minimum_group_fraction=np.bincount(cluster_assignments[:, ci]).min()/valid.sum()))
        for repeat in range(cfg.split_repeats):
            split_labels = [cut_tree(linkage(((raw[repeat, half, valid]-center)/scale)[:, columns], method='ward'),
                                     n_clusters=list(cfg.cluster_counts)) for half in [0, 1]]
            for ci, count in enumerate(cfg.cluster_counts):
                stability_rows.append(dict(profile=profile, clusters=count, repeat=repeat,
                                           adjusted_rand=adjusted_rand_score(split_labels[0][:, ci], split_labels[1][:, ci])))
    pd.DataFrame(stability_rows).to_csv(output/'observed_response_cluster_stability.csv', index=False)
    pd.DataFrame(size_rows).to_csv(output/'observed_response_cluster_sizes.csv', index=False)
    frame = scores.loc[scores.window.eq('0_1s') & scores.eligible].copy()
    for condition in ['reward', 'omission']:
        frame['observed_'+condition] = (frame[f'contra_{condition}_baseline_change_hz']-
                                         frame[f'ipsi_{condition}_baseline_change_hz'])/frame.response_sd_hz
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    extent = max(frame[['observed_reward', 'observed_omission', 'contra_minus_ipsi_reward_sd',
                        'contra_minus_ipsi_omission_sd']].abs().max())*1.05
    for ax, x, y, title in [(axes[0], 'observed_reward', 'observed_omission', 'Observed baseline-subtracted responses'),
                             (axes[1], 'contra_minus_ipsi_reward_sd', 'contra_minus_ipsi_omission_sd', 'Adjusted model responses')]:
        ax.scatter(frame[x], frame[y], s=8, alpha=.3, color='#357EB0', edgecolors='none')
        ax.plot([-extent, extent], [-extent, extent], '--', color='grey', lw=.8)
        ax.axhline(0, color='grey', lw=.7)
        ax.axvline(0, color='grey', lw=.7)
        ax.set(xlim=(-extent, extent), ylim=(-extent, extent), title=title,
               xlabel='Contra − ipsi: reward (response SD)', ylabel='Contra − ipsi: omission (response SD)')
        ax.set_xscale('symlog', linthresh=1)
        ax.set_yscale('symlog', linthresh=1)
    ax = axes[2]
    for i, (kind, color) in enumerate([('observed', '#888888'), ('adjusted', '#357EB0')]):
        vals = reliability.loc[reliability.method.eq(kind)].groupby('feature').spearman_rho.mean().reindex(labels)
        ax.bar(np.arange(3)+(i-.5)*.35, vals, width=.35, color=color, label=kind.capitalize())
    ax.set(xticks=range(3), xticklabels=['Reward −\nomission', 'Side: reward', 'Side: omission'],
           ylim=(0, 1), ylabel='Mean independent-half Spearman correlation', title='Response reliability')
    ax.legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Ipsilateral versus contralateral responses across reward and omission', fontsize=18, y=.97)
    fig.text(.05, .04, 'Each dot is one unit. Positive = contralateral preference; negative = ipsilateral preference. '
             'Opposite-sign quadrants indicate an estimated preference reversal.\n'
             'Observed: mean 0–1 s outcome firing minus 1 s pre-cue firing, within each choice/outcome condition. '
             'Adjusted: side contrasts from the full RPE/outcome model.\n'
             'Shared symmetric-log scales, linear within ±1 SD. Adjustments include licking and pre-cue rate: these test residual side tuning beyond those variables.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.05, right=.98, top=.83, bottom=.25, wspace=.40)
    fig.savefig(output/'ipsi_contra_outcome_responses.png', dpi=180, facecolor='white')
    plt.close(fig)
