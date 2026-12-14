"""Rate-adjusted comparisons and figures for fixed-cluster RPE analyses."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer


METRICS = ['positive_rpe_slope_sd', 'negative_rpe_magnitude_slope_sd',
           'reward_contrast_at_q_half_sd', 'split_gain_cv_r2']


def basis(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return u[:, s > max(s.max(), 1)*1e-10]


def summarize_clusters(scores, cfg, output):
    rows, summaries, adjusted = [], [], []
    rng = np.random.default_rng(cfg.seed)
    for window, frame in scores.groupby('window', sort=False):
        frame = frame.loc[np.isfinite(frame[METRICS]).all(axis=1)].reset_index(drop=True)
        spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
        rate = np.log(frame.sampled_firing_rate_hz.to_numpy())[:, None]
        nuisance = np.column_stack([np.ones(len(frame)), pd.get_dummies(frame.recording_id, drop_first=True),
                                    spline.fit_transform(rate)])
        q = basis(nuisance)
        y = frame[METRICS].to_numpy()
        residual = y-q@(q.T@y)
        for i, name in enumerate(METRICS):
            frame[name+'_adjusted'] = residual[:, i]
        adjusted.append(frame)
        strata = []
        for _, session in frame.groupby('recording_id'):
            bins = pd.qcut(session.sampled_firing_rate_hz, 5, labels=False, duplicates='drop')
            for _, indices in session.groupby(bins).groups.items():
                strata.append(np.asarray(indices))
        permutations = np.tile(np.arange(len(frame))[:, None], (1, cfg.permutations))
        for column in range(cfg.permutations):
            for indices in strata:
                permutations[indices, column] = rng.permutation(indices)
        null_residuals = [residual[:, col][permutations] for col in range(len(METRICS))]
        # Freedman–Lane residual permutations restricted to recording and rate quintile.
        null_denominators = [(r*r).sum(axis=0)-((q.T@r)**2).sum(axis=0) for r in null_residuals]
        for count in cfg.cluster_sensitivity:
            column = f'cluster_k{count}'
            c = pd.get_dummies(frame[column], drop_first=True).to_numpy(float)
            extra = basis(c-q@(q.T@c))
            observed = ((extra.T@residual)**2).sum(axis=0)/((residual*residual).sum(axis=0))
            for j, metric in enumerate(METRICS):
                null = ((extra.T@null_residuals[j])**2).sum(axis=0)/null_denominators[j]
                rows.append(dict(window=window, clusters=int(count), metric=metric,
                                 partial_r2=observed[j], permutation_p=(1+(null >= observed[j]).sum())/(1+len(null)),
                                 neurons=len(frame)))
            for cluster, g in frame.groupby(column):
                for metric in METRICS:
                    summaries.append(dict(window=window, clusters=int(count), cluster=int(cluster), metric=metric,
                                          neurons=len(g), sessions=g.recording_id.nunique(), mean=g[metric].mean(),
                                          median=g[metric].median(), adjusted_mean=g[metric+'_adjusted'].mean()))
    tests = pd.DataFrame(rows)
    p = tests.permutation_p.to_numpy()
    order = np.argsort(p)
    corrected = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    tests['fdr_q'] = np.nan
    tests.loc[order, 'fdr_q'] = np.minimum(corrected, 1)
    tests.to_csv(output/'cluster_association_tests.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/'cluster_summary.csv', index=False)
    pd.concat(adjusted).to_csv(output/'rate_session_adjusted_scores.csv', index=False)
    print('Primary four-cluster comparisons after session and firing-rate adjustment:', flush=True)
    print(tests.loc[tests.clusters.eq(cfg.clusters)].to_string(index=False), flush=True)
    return summary


def plot_results(scores, fits, members, summary, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = plt.get_cmap('tab10').colors
    k = int(cfg.clusters)
    cluster_column = f'cluster_k{k}'
    start, stop = cfg.response_windows[0]
    window = f'{start:g}_{stop:g}s'
    primary = scores.loc[scores.window.eq(window)]
    adjusted = pd.read_csv(output/'rate_session_adjusted_scores.csv')
    adjusted = adjusted.loc[adjusted.window.eq(window)]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10))
    ax = axes[0, 0]
    for cluster, g in members.groupby(cluster_column):
        ax.scatter(g.trained_umap_1, g.trained_umap_2, s=12, alpha=.7, color=colors[int(cluster)-1],
                   edgecolors='none', label=f'C{cluster}: {len(g)} neurons')
    ax.set(title='Fixed epoch-10 Ward groups', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.legend(frameon=False, fontsize=9)
    ax = axes[0, 1]
    for cluster, g in primary.groupby(cluster_column):
        ax.scatter(g.positive_rpe_slope_sd, g.negative_rpe_magnitude_slope_sd, s=10,
                   alpha=.25, color=colors[int(cluster)-1], edgecolors='none')
    ax.axhline(0, color='grey', lw=.8)
    ax.axvline(0, color='grey', lw=.8)
    ax.set(title='Separate positive and negative error tuning',
           xlabel='Positive-RPE slope (response SD / unit error)',
           ylabel='Negative-error magnitude slope (SD / unit error)')
    ax.text(.03, .97, 'Both slopes control for reward versus omission', transform=ax.transAxes,
            va='top', fontsize=9)
    ax = axes[1, 0]
    for offset, metric, marker, label in [(-.13, METRICS[0], 'o', 'Positive RPE'),
                                         (.13, METRICS[1], 's', 'Negative RPE magnitude')]:
        for cluster, g in adjusted.groupby(cluster_column):
            session_means = g.groupby('recording_id')[metric+'_adjusted'].mean()
            x = cluster+offset
            ax.scatter(np.full(len(session_means), x), session_means, s=15, alpha=.4,
                       marker=marker, color=colors[int(cluster)-1])
            ax.scatter(x, g[metric+'_adjusted'].mean(), s=90, marker=marker,
                       color=colors[int(cluster)-1], edgecolor='black', linewidth=.7)
    ax.axhline(0, color='grey', lw=.8)
    ax.set(xticks=range(1, k+1), xticklabels=[f'C{i}' for i in range(1, k+1)],
           title='After adjusting for session and firing rate', ylabel='Residual RPE slope (response SD / unit error)')
    ax.legend(handles=[Line2D([], [], color='grey', marker=m, linestyle='', label=l)
                       for m, l in [('o', 'Positive RPE'), ('s', 'Negative RPE magnitude')]], frameon=False, fontsize=9)
    ax = axes[1, 1]
    rng = np.random.default_rng(0)
    for cluster, g in primary.groupby(cluster_column):
        ax.scatter(cluster+rng.uniform(-.2, .2, len(g)), 100*g.split_gain_cv_r2, s=8,
                   alpha=.35, color=colors[int(cluster)-1], edgecolors='none')
        ax.plot([cluster-.23, cluster+.23], [100*g.split_gain_cv_r2.median()]*2, color='black', lw=2)
    ax.axhline(0, color='grey', lw=.8)
    ax.set_yscale('symlog', linthresh=2)
    ax.set(xticks=range(1, k+1), xticklabels=[f'C{i}' for i in range(1, k+1)],
           title='Does RPE improve held-out neural prediction?',
           ylabel='Split-RPE minus outcome-only CV R² (pp; symlog)')
    for ax in axes.ravel():
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Epoch 10: cluster differences in outcome and prediction-error responses', fontsize=17, y=.98)
    fig.text(.07, .035, f'{start:g}–{stop:g} s after outcome · {len(primary):,} neurons · behavior-only fitted Q-learning · fixed k={k}\n'
             'Neural models control for outcome, choice, outcome × choice, session time, reaction time, licking and pre-cue firing.\n'
             'Small points in lower-left panel: session means; large points: neuron-weighted means. Neural CV: five contiguous folds with trial gaps.\n'
             'Negative-error magnitude = max(Qchosen − reward, 0): positive slope means stronger firing for more unexpected omissions.',
             fontsize=9, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, top=.91, bottom=.18, hspace=.38, wspace=.28)
    fig.savefig(output/'epoch10_cluster_rpe_comparison.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    x = np.arange(len(fits))
    names = [f'{r.split("_")[0]}\n{r.split("_")[1]}' for r in fits.recording_id]
    for column, label, color in [('q_learning', 'Q-learning', '#277DA8'), ('side_bias', 'Side bias', '#999999'),
                                 ('previous_choice', 'Previous choice', '#C87632')]:
        axes[0].plot(x, fits[column+'_heldout_log_loss'], 'o-', ms=4, color=color, label=label)
    axes[0].set(xticks=x, xticklabels=names, title='Behavior: predict final 20% of choices', ylabel='Held-out log loss (lower is better)')
    axes[0].tick_params(axis='x', labelrotation=70, labelsize=8)
    axes[0].legend(frameon=False, fontsize=9)
    tests = pd.read_csv(output/'cluster_association_tests.csv')
    for index, metric in enumerate(METRICS[:2]):
        for win, style in [('0_1s', '-'), ('1_2s', '--')]:
            g = tests.loc[tests.metric.eq(metric)&tests.window.eq(win)]
            label = ('Positive RPE' if index == 0 else 'Negative magnitude')+' · '+win.replace('_', '–')
            axes[1].plot(g.clusters, 100*g.partial_r2, style+'o', ms=4, color=colors[index], label=label)
    axes[1].set(xlabel='Number of Ward clusters', ylabel='Additional variance explained by cluster (%)',
                title='Cluster-count and response-window sensitivity')
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.text(.07, .025, 'Behavior model fitted on first 80%; later choices predicted sequentially using previous observed outcomes.\n'
             'Sensitivity panel: in-sample partial R² after session and log-rate spline adjustment; descriptive, not cross-validated prediction.', fontsize=9)
    fig.subplots_adjust(left=.07, right=.98, top=.90, bottom=.32, wspace=.28)
    fig.savefig(output/'behavior_validation_and_cluster_sensitivity.png', dpi=180, facecolor='white')
    plt.close(fig)
