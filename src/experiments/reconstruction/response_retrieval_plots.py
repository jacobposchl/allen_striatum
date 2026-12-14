"""Paired neuron summaries for observed response retrieval."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_and_plot(scores, output, cfg):
    methods = ['joint', 'smoothed_activity', 'activity_pca', 'glm', 'random']
    labels = ['Joint\nrepresentation', 'Smoothed\nactivity', 'Activity PCA\n(8 components)', 'GLM\nresponse', 'Random']
    searches = ['same_neuron', 'same_trial', 'different_both']
    titles = ['Same neuron\nDifferent trials', 'Different neurons\nSame trial', 'Different neurons\nDifferent trials']
    colors = ['#247e9b', '#d18b3c', '#8872b1', '#629450', '#999999']
    summary, audit, neuron_scores, comparisons = [], [], [], []
    rng = np.random.default_rng(int(cfg.seed))
    for metric in ['pairwise_r', 'pooled_r']:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharey=True, layout='constrained')
        for panel, search in enumerate(searches):
            selected = scores[scores.search.eq(search)]
            paired = selected.pivot(index=['anchor_index', 'unit_id', 'activity_range'], columns='method', values=metric)
            paired = paired.reindex(columns=methods)
            supported = paired.dropna()
            for group in ['all', 'low', 'medium', 'high']:
                group_pairs = supported if group == 'all' else supported[supported.index.get_level_values('activity_range') == group]
                values = group_pairs.groupby(level='unit_id').mean()
                if not len(values):
                    continue
                samples = rng.integers(0, len(values), (int(cfg.bootstrap_repeats), len(values)))
                for method in methods:
                    distribution = values[method].to_numpy()
                    median = np.median(distribution)
                    lo, hi = np.quantile(np.median(distribution[samples], axis=1), [.025, .975])
                    summary.append(dict(metric=metric, search=search, activity_range=group, method=method,
                        anchors=len(group_pairs), neurons=len(values), median_r=median, ci_low=lo, ci_high=hi))
                    if method != 'joint':
                        differences = (values['joint'] - values[method]).to_numpy()
                        dlo, dhi = np.quantile(np.median(differences[samples], axis=1), [.025, .975])
                        comparisons.append(dict(metric=metric, search=search, activity_range=group,
                            comparator=method, neurons=len(values), median_paired_delta=np.median(differences),
                            ci_low=dlo, ci_high=dhi, fraction_joint_higher=np.mean(differences > 0)))
                if group == 'all':
                    frame = values.reset_index().melt(id_vars='unit_id', var_name='method', value_name='r')
                    frame['metric'], frame['search'] = metric, search
                    neuron_scores.append(frame)
            audit.append(dict(metric=metric, search=search, selected_anchors=len(paired),
                              supported_anchors=len(supported), supported_neurons=supported.index.get_level_values('unit_id').nunique()))
            ax = axes[panel]
            rows = pd.DataFrame(summary)
            rows = rows[rows.metric.eq(metric) & rows.search.eq(search) & rows.activity_range.eq('all')].set_index('method')
            unit_values = supported.groupby(level='unit_id').mean()
            for x, (method, color) in enumerate(zip(methods, colors)):
                if method not in rows.index:
                    continue
                row = rows.loc[method]
                jitter = rng.uniform(-.10, .10, len(unit_values))
                ax.scatter(x + jitter, unit_values[method], s=8, color=color, alpha=.16, linewidths=0)
                ax.errorbar(x, row.median_r, yerr=[[row.median_r-row.ci_low], [row.ci_high-row.median_r]],
                            fmt='o', color=color, markersize=8, capsize=5, lw=2)
                ax.annotate(f'{row.median_r:.2f}', (x, row.ci_high), xytext=(0, 7),
                            textcoords='offset points', ha='center', fontsize=10)
            ax.axhline(0, color='#aaa', lw=.8)
            ax.set_xticks(range(len(methods)), labels, fontsize=10)
            ax.set_title(f'{titles[panel]}\n{len(unit_values)} neurons · {len(supported)} anchors', fontsize=13)
            ax.set_xlim(-.5, 4.5)
            ax.set_ylim(-1, 1)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Observed response-shape similarity (r)', fontsize=12)
        explanation = 'Mean similarity to 10 individual neighbors' if metric == 'pairwise_r' else 'Similarity to the average of 10 neighbor shapes'
        scope = 'Full observed window: −0.5 to +3 s · All 35 bins scored' if cfg.get('score_scope') == 'full_window' else 'Anchor scored on hidden observations'
        fig.suptitle(f'December 10 · {explanation}\n100-ms temporal smoothing · {scope}', fontsize=15)
        fig.savefig(output / f'observed_retrieval_{metric}.png', dpi=int(cfg.dpi))
        plt.close(fig)
    pd.DataFrame(summary).to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(audit).to_csv(output / 'support.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output / 'paired_comparisons.csv', index=False)
    pd.concat(neuron_scores, ignore_index=True).to_csv(output / 'neuron_scores.csv', index=False)
    print(pd.DataFrame(summary).query("activity_range == 'all'")[['metric', 'search', 'method', 'anchors', 'neurons', 'median_r']].to_string(index=False), flush=True)
