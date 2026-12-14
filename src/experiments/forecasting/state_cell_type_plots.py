"""Display D1/D2 separation and its held-out state recurrence."""
import numpy as np
import pandas as pd


def plot_results(table, scores, null, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    pre = table.trained_separate_pre_separation.to_numpy()
    post = table.trained_separate_post_separation.to_numpy()
    ax = axes[0, 0]
    ax.plot(table.goCue_start_time/60, pre, color='#317ca6', alpha=.7, lw=.8, label='Pre-cue [−1, 0) s')
    ax.plot(table.goCue_start_time/60, post, color='#cf7840', alpha=.7, lw=.8, label='Post-cue [0, 1) s')
    ax.axhline(0, color='#555', ls='--', lw=1)
    ax.set(xlabel='Recording time (min)', ylabel='Between-type minus within-type distance',
           title='Does D1/D2 separation vary across trials?')
    ax.legend(frameon=False, fontsize=9)
    ax = axes[0, 1]
    group = null.loc[null.phase.eq('both')]
    observed = group.loc[group.assignment.eq(0), 'mean_separation'].iloc[0]
    ax.hist(group.loc[group.assignment.ne(0), 'mean_separation'], bins=25, color='#abb2ba')
    ax.axvline(observed, color='#157aa5', lw=2, label=f'D1/D2: {observed:.4f}')
    ax.axvline(0, color='#555', ls='--', lw=1)
    ax.set(xlabel='Mean separation on held-out trials', ylabel='Shuffled label assignments',
           title='Recorded types versus matched random groups')
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1, 0]
    methods = ['trained_full', 'trained_separate', 'untrained_separate', 'rate_speed']
    labels = ['Trained\nshared inputs', 'Trained\nseparate inputs', 'Untrained\nseparate inputs', 'Rate + speed\nseparate inputs']
    colors = ['#5aa0bf', '#21528c', '#8c969e', '#38845a']
    group = scores.loc[scores.phase.eq('both')].set_index('method')
    for i, method in enumerate(methods):
        row = group.loc[method]
        ax.plot([i, i], [row.ci_low*100, row.ci_high*100], color=colors[i], lw=2)
        ax.scatter(i, row.difference_reduction*100, color=colors[i], s=45)
        ax.annotate(f'{row.difference_reduction*100:.1f}%', (i, row.difference_reduction*100),
                    xytext=(0, 9), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(range(4), labels, fontsize=9)
    ax.axhline(0, color='#555', ls='--', lw=1)
    ax.set(ylabel='Less difference in separation than random (%)',
           title='Does similar population state mean similar D1/D2 separation?')
    ax.margins(y=.2)
    ax = axes[1, 1]
    predictions = pd.read_csv(output/'heldout_predictions.csv')
    predictions = predictions.loc[predictions.method.eq('trained_separate') & predictions.phase.eq('both')]
    low = min(predictions.actual.min(), predictions.prediction.min())
    high = max(predictions.actual.max(), predictions.prediction.max())
    ax.plot([low, high], [low, high], '--', color='#777', lw=1)
    ax.scatter(predictions.prediction, predictions.actual, c='#21528c', alpha=.75, s=25)
    row = group.loc['trained_separate']
    ax.set(xlabel='Separation predicted by 10 training neighbors', ylabel='Observed separation in held-out trial',
           title=f'Prediction MSE improvement: {row.prediction_mse_reduction:.1%}\n'
                 f'95% interval: {row.prediction_ci_low:.1%} to {row.prediction_ci_high:.1%}')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · state-dependent separation of 67 D1 and 57 D2 recorded labels\n'
                 'Primary: 194 unlabeled units select states; 124 labeled units supply embeddings\n'
                 '88 held-out trials · references 2–10 min away · pointwise 95% block-bootstrap intervals', fontsize=13)
    fig.savefig(output/'state_cell_type_separation.png', dpi=180, facecolor='white')
    plt.close(fig)
