"""Matched-trial model comparison using within-session dynamic-state neighborhoods."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import pairwise_distances

from src.common.analysis import sha256
from src.data.io import require_compute
from src.experiments.forecasting.cue_reward_neighbors import enrichment, neighbor_graph
from src.experiments.forecasting.cue_trial import TARGET_LABELS

TITLES = {'choice': 'Left versus right', 'reward': 'Reward versus omission',
          'choice_reward': 'Choice × outcome (four labels)'}
MODELS = ['old', 'new', 'time']


def load_matched(old_source, new_source):
    tables, features, provenance = [], {}, {}
    columns = ['trial_key', 'recording_id', 'stored_trial_index', 'session', 'animal',
               'goCue_start_time', 'window_start_s', 'window_stop_s', *TITLES]
    for name, source in [('old', Path(old_source)), ('new', Path(new_source))]:
        table = pd.read_csv(source / 'coordinates.csv')
        if table.trial_key.duplicated().any():
            raise ValueError(f'Duplicate {name} trial identities')
        order = np.argsort(table.trial_key.to_numpy(), kind='stable')
        tables.append(table.iloc[order][columns].reset_index(drop=True))
        values = np.load(source / 'cache/dynamic_latents.npy')
        if values.shape != (len(table), 64) or not np.isfinite(values).all():
            raise ValueError(f'Expected finite 64D cue-centered states for {name}')
        features[name] = values[order]
        settings = OmegaConf.load(source / 'config.yaml')
        provenance[name] = dict(coordinates_sha256=sha256(source / 'coordinates.csv'),
                                features_sha256=sha256(source / 'cache/dynamic_latents.npy'),
                                checkpoint_sha256=settings.checkpoint_sha256)
    pd.testing.assert_frame_equal(tables[0], tables[1])
    table = tables[0]
    for target, labels in TARGET_LABELS.items():
        if not table[target].isin(range(len(labels))).all():
            raise ValueError(f'Missing or invalid {target} labels in matched trial cohort')
    if not np.array_equal(table.choice_reward, 2 * table.choice + 1 - table.reward):
        raise ValueError('Inconsistent choice/outcome interaction labels')
    return table, features, provenance


def block_bootstrap(observed, chance, times, repeats, blocks, seed):
    """Paired query-block resampling, conditional on fixed reference neighborhoods."""
    groups = np.minimum((times - times.min()) / np.ptp(times) * blocks, blocks - 1).astype(int)
    unique = np.unique(groups)
    sums = np.stack([observed[groups == group].sum(axis=0) for group in unique])
    baselines = np.array([chance[groups == group].sum() for group in unique])
    draws = np.random.default_rng(seed).multinomial(len(unique), np.ones(len(unique)) / len(unique), repeats)
    return (draws @ sums) / (draws @ baselines)[:, None]


def circular_null(labels, eligible, graphs, k):
    """Rotate labels identically for both models, retaining runs in valid-trial order."""
    values = np.empty((len(labels) - 1, len(graphs)))
    counts = eligible.sum(axis=1)
    for row, shift in enumerate(range(1, len(labels))):
        shifted = np.roll(labels, shift)
        same = shifted[:, None] == shifted[None, :]
        chance = ((same & eligible).sum(axis=1) / counts).mean()
        for column, nearest in enumerate(graphs):
            values[row, column] = (shifted[:, None] == shifted[nearest[:, :k]]).mean() / chance
    return values


def run(cfg):
    require_compute()
    ks = sorted(set(int(k) for k in cfg.neighbors))
    primary = int(cfg.primary_neighbors)
    if (not ks or min(ks) < 1 or primary not in ks or cfg.bootstrap_repeats < 1 or
            cfg.temporal_blocks < 2 or min(cfg.exclude_trial_distances) < 0):
        raise ValueError('Invalid neighbor, exclusion, or bootstrap settings')
    if not set(cfg.targets) <= set(TITLES) or not set(cfg.metrics) <= {'cosine', 'euclidean'}:
        raise ValueError('Unsupported targets or distance metrics')
    table, features, provenance = load_matched(cfg.old_source, cfg.new_source)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    scores, queries, labels_rows, null_rows = [], [], [], []
    bootstrap_samples = {}
    sessions = []
    for session_index, (recording, raw) in enumerate(table.groupby('recording_id', sort=True)):
        subset = raw.sort_values('stored_trial_index')
        ids = subset.index.to_numpy()
        session = subset.session.iloc[0][:10]
        sessions.append(session)
        times = subset.goCue_start_time.to_numpy()
        distances = {(metric, model): pairwise_distances(features[model][ids], metric=metric)
                     for metric in cfg.metrics for model in ['old', 'new']}
        time_distance = abs(times[:, None] - times[None, :])
        for metric in cfg.metrics:
            for exclusion in cfg.exclude_trial_distances:
                graphs = [neighbor_graph(time_distance if model == 'time' else distances[metric, model],
                                         subset, 'all_trials', exclusion, max(ks)) for model in MODELS]
                q, eligible, _ = graphs[0]
                for target in cfg.targets:
                    labels = subset[target].to_numpy(int)
                    same = labels[:, None] == labels[None, :]
                    key = (session, metric, exclusion, target)
                    for k in ks:
                        results = [enrichment(same, q, eligible, graph[2], k) for graph in graphs]
                        observed = np.column_stack([result[0] for result in results])
                        chance = results[0][1]
                        boot = None
                        if k == primary:
                            boot = block_bootstrap(observed, chance, times, cfg.bootstrap_repeats,
                                                   cfg.temporal_blocks, cfg.seed + session_index)
                            bootstrap_samples[key] = boot
                            null = circular_null(labels, eligible, [graph[2] for graph in graphs], k)
                            for column, model in enumerate(MODELS):
                                queries.append(pd.DataFrame(dict(session=session, recording_id=recording,
                                    trial_key=subset.trial_key.to_numpy(), stored_trial_index=subset.stored_trial_index.to_numpy(),
                                    cue_time_s=times, metric=metric, excluded_trial_distance=exclusion,
                                    target=target, model=model, query_label=labels, neighbors=k,
                                    observed_agreement=observed[:, column], chance_agreement=chance)))
                                null_rows.append(pd.DataFrame(dict(session=session, metric=metric,
                                    excluded_trial_distance=exclusion, target=target, model=model,
                                    shift=np.arange(1, len(labels)), enrichment=null[:, column])))
                                for label in np.unique(labels):
                                    mask = labels == label
                                    labels_rows.append(dict(session=session, metric=metric,
                                        excluded_trial_distance=exclusion, target=target, model=model, neighbors=k,
                                        label=TARGET_LABELS[target][label], trials=int(mask.sum()),
                                        observed_agreement=observed[mask, column].mean(),
                                        chance_agreement=chance[mask].mean(),
                                        enrichment=observed[mask, column].mean() / chance[mask].mean()))
                        for column, model in enumerate(MODELS):
                            ratio = observed[:, column].mean() / chance.mean()
                            row = dict(session=session, metric=metric, excluded_trial_distance=exclusion,
                                       target=target, model=model, neighbors=k, trials=len(subset),
                                       observed_agreement=observed[:, column].mean(), chance_agreement=chance.mean(),
                                       enrichment=ratio)
                            if boot is not None:
                                low, high = np.quantile(boot[:, column], [.025, .975])
                                row.update(ci_low=low, ci_high=high,
                                           shift_null_mean=null[:, column].mean(),
                                           shift_p=(1 + (null[:, column] >= ratio - 1e-12).sum()) / len(labels))
                            scores.append(row)
        print(f'{session}: compared {len(subset)} matched trials, both metrics and temporal exclusions', flush=True)
    scores = pd.DataFrame(scores)
    # Equal-session summaries keep the long December recording from dominating.
    aggregate = []
    for group_key, group in scores.groupby(['metric', 'excluded_trial_distance', 'target', 'model', 'neighbors']):
        metric, exclusion, target, model, k = group_key
        row = dict(zip(['metric', 'excluded_trial_distance', 'target', 'model', 'neighbors'], group_key))
        row.update(session='All four (equal weight)', trials=len(table),
                   observed_agreement=group.observed_agreement.mean(),
                   chance_agreement=group.chance_agreement.mean(), enrichment=group.enrichment.mean())
        if k == primary:
            column = MODELS.index(model)
            boot = np.mean([bootstrap_samples[s, metric, exclusion, target][:, column] for s in sessions], axis=0)
            row.update(ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975))
        aggregate.append(row)
    scores = pd.concat([scores, pd.DataFrame(aggregate)], ignore_index=True)
    comparisons = []
    primary_scores = scores.loc[scores.neighbors.eq(primary)]
    for (session, metric, exclusion, target), group in primary_scores.groupby(
            ['session', 'metric', 'excluded_trial_distance', 'target']):
        values = group.set_index('model')
        if session in sessions:
            boot = bootstrap_samples[session, metric, exclusion, target]
        else:
            boot = np.mean([bootstrap_samples[s, metric, exclusion, target] for s in sessions], axis=0)
        delta = boot[:, 1] - boot[:, 0]
        comparisons.append(dict(session=session, metric=metric, excluded_trial_distance=exclusion,
            target=target, neighbors=primary, old_enrichment=values.loc['old', 'enrichment'],
            new_enrichment=values.loc['new', 'enrichment'],
            new_minus_old=values.loc['new', 'enrichment'] - values.loc['old', 'enrichment'],
            difference_ci_low=np.quantile(delta, .025), difference_ci_high=np.quantile(delta, .975)))
    # False-discovery adjustment includes both metrics, models, targets, exclusions, and sessions.
    tested = scores.index[scores.shift_p.notna()]
    p = scores.loc[tested, 'shift_p'].to_numpy()
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    scores.loc[tested[order], 'shift_q_bh'] = q
    scores.to_csv(output / 'enrichment_scores.csv', index=False)
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(output / 'paired_model_differences.csv', index=False)
    pd.concat(queries, ignore_index=True).to_csv(output / 'query_agreement.csv', index=False)
    pd.DataFrame(labels_rows).to_csv(output / 'per_label_enrichment.csv', index=False)
    pd.concat(null_rows, ignore_index=True).to_csv(output / 'temporal_shift_null.csv', index=False)
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(provenance=provenance, label_mapping=TARGET_LABELS,
        feature_definition='Raw concatenated 32D pre-cue and 32D post-cue states, -1 to +1 s. No UMAP or fitted scaling.',
        cohort='Identical valid trials in both models. All trials used descriptively, with neighbors restricted to the same recording.',
        baseline='Mean neighbor exact-label agreement / mean eligible-reference exact-label agreement; chance=1. Self excluded; optional inclusive +/-10 original-trial exclusion.',
        aggregate='Arithmetic mean of four session enrichment ratios, not ratio of aggregate agreement means.',
        uncertainty='Paired resampling of ten equal-duration query blocks within each session, fixed reference graph. Aggregate keeps sessions fixed with equal weight; not between-animal uncertainty. Pointwise 95% intervals.',
        temporal_null='All nonzero circular shifts of labels along valid trials within session, identical shifts for both models. Exploratory stationarity assumption; preserves retained runs, not original missing-trial spacing. BH over all reported session tests including metric sensitivity and time control.',
        interpretation='Descriptive neighborhood organization, not held-out prediction accuracy. Models trained without behavioral labels. Four-class enrichment alone does not establish a statistical interaction.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot_comparison(scores, comparisons, output, primary)
    print(comparisons.loc[comparisons.metric.eq('euclidean') & comparisons.excluded_trial_distance.eq(0)].to_string(index=False))
    print(f'Saved matched nearest-neighbor comparison: {output}', flush=True)


def plot_comparison(scores, comparisons, output, primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    sessions = list(scores.session.unique())
    x = np.arange(len(sessions))
    ticks = [pd.Timestamp(s).strftime('%b %d') if not s.startswith('All') else 'Four-session\nmean' for s in sessions]
    palette = {'old': '#777777', 'new': '#087e8b', 'time': '#b18a43'}
    names = {'old': 'Old forecasting model', 'new': 'New + geometry', 'time': 'Time-only neighbors'}
    selected = scores.loc[scores.neighbors.eq(primary)]
    for metric in scores.metric.unique():
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey='col')
        fig.subplots_adjust(left=.065, right=.985, bottom=.17, top=.86, hspace=.36, wspace=.22)
        for row, exclusion in enumerate(sorted(scores.excluded_trial_distance.unique())):
            for column, target in enumerate(TITLES):
                axis = axes[row, column]
                for offset, model in zip([-.17, 0, .17], MODELS):
                    data = selected.loc[selected.metric.eq(metric) & selected.target.eq(target) &
                                        selected.excluded_trial_distance.eq(exclusion) & selected.model.eq(model)]
                    data = data.set_index('session').loc[sessions]
                    axis.vlines(x + offset, data.ci_low, data.ci_high, color=palette[model], lw=1.4)
                    axis.scatter(x + offset, data.enrichment, color=palette[model], s=36, label=names[model], zorder=3)
                axis.axhline(1, color='black', ls='--', lw=1)
                axis.set_xticks(x, ticks, fontsize=9)
                axis.set_title(TITLES[target] if row == 0 else 'Exclude ±10 nearby trials', fontsize=12)
                if column == 0:
                    axis.set_ylabel(('Self excluded' if row == 0 else 'Nearby trials excluded') + '\nNeighbor agreement / chance')
                axis.spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .07), ncol=3, frameon=False)
        fig.suptitle(f'Behavioral enrichment in dynamic-state neighborhoods · {metric} distance\n'
                     f'{primary} nearest trials within the same session · identical 1,367 trials in both models', fontsize=17)
        fig.text(.5, .025, '1 = eligible-pool chance. Raw 64D pre/post-cue states; no UMAP. Bars: 95% paired query-block bootstrap.\n'
                 'Four-session mean weights sessions equally; uncertainty is conditional on these recordings and reference neighborhoods.',
                 ha='center', fontsize=10, color='#444444')
        fig.savefig(output / f'neighbor_enrichment_{metric}.png', dpi=180, facecolor='white')
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.subplots_adjust(left=.07, right=.98, bottom=.26, top=.79, wspace=.27)
    for axis, target in zip(axes, TITLES):
        for exclusion, offset, color in [(0, -.08, '#087e8b'), (10, .08, '#b06436')]:
            data = comparisons.loc[comparisons.metric.eq('euclidean') & comparisons.target.eq(target) &
                                   comparisons.excluded_trial_distance.eq(exclusion)].set_index('session').loc[sessions]
            axis.vlines(x + offset, data.difference_ci_low, data.difference_ci_high, color=color, lw=1.5)
            axis.scatter(x + offset, data.new_minus_old, color=color, s=35,
                         label='Self excluded' if exclusion == 0 else 'Exclude ±10 trials')
        axis.axhline(0, color='black', ls='--', lw=1)
        axis.set(title=TITLES[target], ylabel='New − old enrichment')
        axis.set_xticks(x, ticks, fontsize=9)
        axis.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .06), ncol=2, frameon=False)
    fig.suptitle('Does the geometry objective increase behavioral enrichment?\nEuclidean distance · 10 neighbors · paired 95% query-block intervals', fontsize=16)
    fig.text(.5, .02, 'Positive = stronger enrichment with geometry. Pointwise intervals, conditional on these four recordings.', ha='center', fontsize=10)
    fig.savefig(output / 'paired_enrichment_change.png', dpi=180, facecolor='white')
    plt.close(fig)
