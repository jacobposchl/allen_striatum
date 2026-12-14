"""Trial-weighted decoding metrics and block uncertainty for fixed held-out predictions."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


class TrialMetric:
    """Cache score ordering or squared errors for repeated trial-block resampling."""

    def __init__(self, target, prediction, trial_rows, binary, trial_count, folds=None):
        self.binary = binary
        self.folds = folds
        self.target = np.full(trial_count, np.nan)
        self.target[trial_rows] = target
        counts = np.bincount(trial_rows, minlength=trial_count)
        self.valid = counts > 0
        self.fold_metrics = []
        if binary and folds is not None:
            for fold in np.unique(folds):
                use = folds[trial_rows] == fold
                if np.unique(target[use]).size == 2:
                    metric = TrialMetric(target[use], prediction[use], trial_rows[use], binary, trial_count)
                    self.fold_metrics.append(metric)
            if not self.fold_metrics:
                raise ValueError('No held-out block contains both classes')
            return
        if binary:
            order = np.argsort(prediction, kind='stable')
            self.trials = trial_rows[order]
            self.positive = target[order]
            self.weight = 1/counts[self.trials]
            self.groups = np.r_[0, np.flatnonzero(np.diff(prediction[order]))+1]
        else:
            self.error = np.divide(np.bincount(trial_rows, weights=(target-prediction)**2, minlength=trial_count),
                                   counts, out=np.zeros(trial_count), where=counts > 0)

    def __call__(self, trial_weights):
        if self.fold_metrics:
            scores = np.array([metric(trial_weights) for metric in self.fold_metrics])
            weights = np.array([trial_weights[metric.valid].sum() for metric in self.fold_metrics])
            valid = np.isfinite(scores) & (weights > 0)
            return np.average(scores[valid], weights=weights[valid]) if valid.any() else np.nan
        if self.binary:
            weights = trial_weights[self.trials]*self.weight
            positive = np.add.reduceat(weights*self.positive, self.groups)
            negative = np.add.reduceat(weights*(1-self.positive), self.groups)
            denominator = positive.sum()*negative.sum()
            return np.dot(positive, np.cumsum(negative)-.5*negative)/denominator if denominator > 0 else np.nan
        weights, target = trial_weights[self.valid], self.target[self.valid]
        if weights.sum() == 0:
            return np.nan
        if self.folds is None:
            mean = np.average(target, weights=weights)
            denominator = np.dot(weights, (target-mean)**2)
        else:
            denominator = 0
            for fold in np.unique(self.folds):
                use = self.folds[self.valid] == fold
                if weights[use].sum() > 0:
                    mean = np.average(target[use], weights=weights[use])
                    denominator += np.dot(weights[use], (target[use]-mean)**2)
        return 1-np.dot(weights, self.error[self.valid])/denominator if denominator > 0 else np.nan


def summarize_predictions(target, prediction, trial_rows, binary, trial_count, bootstrap_counts, folds):
    counts = np.bincount(trial_rows, minlength=trial_count)
    weights = 1/counts[trial_rows]
    pooled_metric = TrialMetric(target, prediction, trial_rows, binary, trial_count)
    pooled = pooled_metric(np.ones(trial_count))
    if binary:
        # Check the cached weighted-AUC calculation against the standard implementation.
        np.testing.assert_allclose(pooled, roc_auc_score(target, prediction, sample_weight=weights))
    metric = TrialMetric(target, prediction, trial_rows, binary, trial_count, folds)
    observed = metric(np.ones(trial_count))
    boot = np.array([metric(counts) for counts in bootstrap_counts])
    lower, upper = np.nanquantile(boot, [.025, .975])
    result = dict(score=observed, ci_low=lower, ci_high=upper, pooled_score=pooled,
                  metric='ROC AUC' if binary else 'Within-block R2',
                  scored_blocks=len(metric.fold_metrics) if binary else len(np.unique(folds)),
                  trials=int(np.count_nonzero(counts)), observations=len(target),
                  mse=float(np.average((target-prediction)**2, weights=weights)))
    if binary:
        result['balanced_accuracy'] = balanced_accuracy_score(target, prediction >= .5, sample_weight=weights)
        result['brier_score'] = np.average((target-np.clip(prediction, 0, 1))**2, weights=weights)
    return result, boot


def plot_results(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'embedding': '#0072b2', 'spike_counts': '#888888', 'bout_inputs': '#e69f00',
              'task_context': '#009e73', 'context_embedding': '#9b4f96'}
    labels = {'embedding': '128D embedding', 'spike_counts': 'Spike counts', 'bout_inputs': 'Lick-event inputs',
              'task_context': 'Task context', 'context_embedding': 'Context + embedding'}
    fig, axes = plt.subplots(2, 2, figsize=(19, 12), gridspec_kw={'height_ratios': [2.3, 1]})
    for row, metric in enumerate(['ROC AUC', 'Within-block R2']):
        for col, level in enumerate(['neuron_trial', 'trial_consensus']):
            ax = axes[row, col]
            part = summary.loc[summary.metric.eq(metric) & summary.level.eq(level)]
            targets = part.target.unique()
            y = np.arange(len(targets))
            for offset, (model, color) in zip(np.linspace(-.28, .28, len(colors)), colors.items()):
                values = part.loc[part.model.eq(model)].set_index('target').loc[targets]
                ax.errorbar(values.score, y+offset,
                            xerr=np.maximum(0, np.vstack([values.score-values.ci_low, values.ci_high-values.score])),
                            fmt='o', ms=5, color=color, capsize=2, label=labels[model])
            ax.set_yticks(y, part.drop_duplicates('target').set_index('target').loc[targets, 'label'])
            ax.invert_yaxis()
            ax.axvline(.5 if metric == 'ROC AUC' else 0, ls='--', lw=1, color='#555555')
            ax.set_xlabel('Within-block ROC AUC (0.5 = chance)' if metric == 'ROC AUC' else 'Within-block R² (0 = held-out block means)')
            if metric == 'ROC AUC':
                ax.set_xlim(min(.25, part.ci_low.min()-.025), 1.01)
            else:
                ax.set_xlim(min(-.1, part.ci_low.min()-.05), max(.5, part.ci_high.max()+.05))
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='x', alpha=.15)
            if row == 0:
                ax.set_title('Individual neuron–trial embeddings' if col == 0 else 'Average predictions across neurons per trial', fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .945), ncol=5, frameon=False)
    fig.suptitle('December 10 · Task decoding from full 128D NuCLR embeddings', fontsize=21, y=.985)
    fig.tight_layout(rect=(.015, .12, .995, .91), h_pad=2.5, w_pad=3)
    fig.text(.04, .035, 'Five contiguous held-out trial blocks; 10-choice-trial gaps; nested regularization selection. Each trial has equal weight.\n'
             'AUC averaged across blocks containing both classes; first block has only left choices. R² removes between-block target variance.\n'
             'Intervals: 95% trial-block bootstrap, conditional on fitted decoders.\n'
             'Encoder previously trained on this recording; embeddings contain population context and explicit lick-event inputs. Linear probes; exploratory within-session results.',
             fontsize=11, linespacing=1.6)
    fig.savefig(output/'task_decoding.png', dpi=180, facecolor='white')
    plt.close(fig)
