"""Continuous linear readouts of cue-trial reward history and programmed probabilities."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.analysis import sha256
from src.data.io import require_compute

TARGETS = {
    'past10_reward_count': 'Rewards in previous 10 trials',
    'history_prediction_error': 'Signed prediction-error proxy',
    'absolute_history_prediction_error': 'Absolute prediction-error proxy',
    'reward_probabilityL': 'Left spout probability',
    'reward_probabilityR': 'Right spout probability',
    'chosen_spout_probability': 'Chosen spout probability',
}
REPRESENTATIONS = ['dynamic', 'untrained_dynamic', 'time_and_history', 'fit_mean']


def bootstrap_metrics(y, predictions, groups, repeats, seed):
    """Use paired resamples of full test segments, conditional on the fitted readouts."""
    rng = np.random.default_rng(seed)
    blocks = np.unique(groups)
    rows = {block: np.flatnonzero(groups == block) for block in blocks}
    scores = {name: [] for name in predictions}
    differences = {name: [] for name in predictions if name != 'dynamic'}
    for _ in range(repeats):
        indices = np.concatenate([rows[block] for block in rng.choice(blocks, len(blocks), replace=True)])
        observed = y[indices]
        denominator = np.sum((observed - observed.mean()) ** 2)
        if denominator <= 1e-12:
            continue
        current = {name: 1 - np.sum((observed - values[indices]) ** 2) / denominator
                   for name, values in predictions.items()}
        for name, score in current.items():
            scores[name].append(score)
        for name in differences:
            differences[name].append(current['dynamic'] - current[name])
    if not scores['dynamic']:
        raise ValueError('No nonconstant bootstrap targets')
    return ({name: np.quantile(values, [.025, .975]) for name, values in scores.items()},
            {name: np.quantile(values, [.025, .975]) for name, values in differences.items()},
            len(scores['dynamic']))


def plot_results(scores, predictions, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ['#186e9c', '#929aa3', '#755799', '#c38c48']
    labels = ['Trained\ndynamics', 'Untrained\ndynamics', 'Time +\nhistory', 'Fit-set\nmean']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for axis, (target, title) in zip(axes.flat, TARGETS.items()):
        subset = scores.loc[scores.target.eq(target)].set_index('representation').loc[REPRESENTATIONS]
        for x, (_, row) in enumerate(subset.iterrows()):
            axis.plot([x, x], [row.r2_ci_low, row.r2_ci_high], color=colors[x], linewidth=2)
            axis.scatter(x, row.r2, color=colors[x], s=40, zorder=3)
            axis.annotate(f'{row.r2:.2f}', (x, row.r2), xytext=(7, 4), textcoords='offset points', fontsize=9)
        axis.axhline(0, color='black', linestyle='--', linewidth=.8)
        axis.set(title=f'{title}\n{int(subset.fit_trials.iloc[0])} fit / {int(subset.test_trials.iloc[0])} test trials',
                 ylabel='Held-out R²', xlim=(-.4, 3.7))
        axis.set_xticks(range(4), labels, fontsize=9)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('December 10 · linear regression probes on original trial features\n'
                 '95% intervals resample test temporal segments; regularization selected on fit trials only', fontsize=14)
    fig.savefig(output / 'reward_probe_scores.png', dpi=180, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for axis, (target, title) in zip(axes.flat, TARGETS.items()):
        points = predictions.loc[predictions.target.eq(target) & predictions.representation.eq('dynamic')]
        low = min(points.actual.min(), points.predicted.min())
        high = max(points.actual.max(), points.predicted.max())
        axis.plot([low, high], [low, high], color='#555555', linestyle='--', linewidth=1)
        axis.scatter(points.actual, points.predicted, color=colors[0], s=20, alpha=.65, edgecolors='white', linewidths=.3)
        axis.set(title=title, xlabel='Observed target', ylabel='Linear prediction')
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Trained dynamic states · held-out predictions\n'
                 'Predictions are not clipped to target bounds; each point is one test trial', fontsize=14)
    fig.savefig(output / 'reward_probe_predictions.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    if cfg.bootstrap_repeats <= 0 or not cfg.ridge_alphas or min(cfg.ridge_alphas) <= 0:
        raise ValueError('Positive bootstrap count and ridge penalties required')
    source, output = Path(cfg.source), Path(cfg.output)
    original = pd.read_csv(source / 'coordinates.csv')
    table = pd.read_csv(source / 'reward_colors/coordinates.csv')
    keys = ['stored_trial_index', 'partition', 'temporal_block', 'umap_1', 'umap_2']
    if not original[keys].equals(table[keys]) or table.stored_trial_index.duplicated().any():
        raise ValueError('Recolored and original trial rows differ')
    with np.load(source / 'trial_features.npz') as saved:
        features = {name: saved[name] for name in REPRESENTATIONS[:-1]}
    for name, values in features.items():
        if values.shape[0] != len(table) or not np.isfinite(values).all():
            raise ValueError(f'Invalid saved features: {name}')
    output.mkdir(parents=True, exist_ok=False)
    scores, prediction_rows, cv_rows, comparison_rows, models = [], [], [], [], {}
    for target in TARGETS:
        labels = table[target].to_numpy(float)
        fit = np.flatnonzero(table.partition.eq('probe') & np.isfinite(labels))
        test = np.flatnonzero(table.partition.eq('test') & np.isfinite(labels))
        fit_groups, test_groups = table.temporal_block.to_numpy()[fit], table.temporal_block.to_numpy()[test]
        if len(fit) < 3 or len(test) < 3 or len(np.unique(fit_groups)) < 3:
            raise ValueError(f'Insufficient data for {target}')
        if np.intersect1d(fit, test).size or np.var(labels[fit]) == 0 or np.var(labels[test]) == 0:
            raise ValueError(f'Invalid fit/test sets for {target}')
        predictions, penalties = {}, {}
        for name, values in features.items():
            search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                                  {'ridge__alpha': list(cfg.ridge_alphas)},
                                  scoring='neg_mean_squared_error', cv=LeaveOneGroupOut(),
                                  n_jobs=1, error_score='raise')
            search.fit(values[fit], labels[fit], groups=fit_groups)
            model = search.best_estimator_
            models[f'{target}/{name}'] = model
            predictions[name] = model.predict(values[test])
            penalties[name] = search.best_params_['ridge__alpha']
            for params, mean in zip(search.cv_results_['params'], search.cv_results_['mean_test_score']):
                cv_rows.append(dict(target=target, representation=name, ridge_alpha=params['ridge__alpha'],
                                    mean_validation_mse=-mean, fit_temporal_segments=len(np.unique(fit_groups))))
        predictions['fit_mean'] = np.full(len(test), labels[fit].mean())
        models[f'{target}/fit_mean'] = float(labels[fit].mean())
        intervals, paired_intervals, valid_bootstraps = bootstrap_metrics(
            labels[test], predictions, test_groups, cfg.bootstrap_repeats, cfg.seed)
        target_scores = {}
        for name, predicted in predictions.items():
            score = r2_score(labels[test], predicted)
            target_scores[name] = score
            scores.append(dict(target=target, representation=name, fit_trials=len(fit), test_trials=len(test),
                               fit_temporal_segments=len(np.unique(fit_groups)), test_temporal_segments=len(np.unique(test_groups)),
                               ridge_alpha=penalties.get(name, np.nan), r2=score,
                               r2_ci_low=intervals[name][0], r2_ci_high=intervals[name][1],
                               mae=mean_absolute_error(labels[test], predicted),
                               rmse=np.sqrt(np.mean((labels[test] - predicted) ** 2)),
                               valid_bootstrap_repeats=valid_bootstraps))
            for row, index in enumerate(test):
                prediction_rows.append(dict(target=target, representation=name,
                                            stored_trial_index=int(table.stored_trial_index.iloc[index]),
                                            temporal_block=int(test_groups[row]), actual=labels[index], predicted=predicted[row]))
        for name, interval in paired_intervals.items():
            comparison_rows.append(dict(target=target, control=name,
                                        delta_r2=target_scores['dynamic'] - target_scores[name],
                                        delta_r2_ci_low=interval[0], delta_r2_ci_high=interval[1]))
        print(f'{TARGETS[target]}: fit={len(fit)}, test={len(test)}, trained R²={target_scores["dynamic"]:.3f}', flush=True)
    scores, predictions = pd.DataFrame(scores), pd.DataFrame(prediction_rows)
    scores.to_csv(output / 'scores.csv', index=False)
    predictions.to_csv(output / 'predictions.csv', index=False)
    pd.DataFrame(cv_rows).to_csv(output / 'regularization_cv.csv', index=False)
    pd.DataFrame(comparison_rows).to_csv(output / 'paired_comparisons.csv', index=False)
    joblib.dump(models, output / 'linear_probes.joblib')
    settings = OmegaConf.to_container(cfg, resolve=True)
    settings.update(targets=TARGETS, source_coordinates_sha256=sha256(source / 'reward_colors/coordinates.csv'),
                    source_features_sha256=sha256(source / 'trial_features.npz'),
                    estimator='StandardScaler + Ridge; leave-one-temporal-segment-out CV on probe rows only',
                    feature_definition='64D concatenated pre-cue and post-cue dynamic states; no UMAP features',
                    uncertainty='95% pointwise paired test-segment bootstrap, conditional on fitted readouts; no multiplicity adjustment',
                    interpretation='Descriptive decoding; overlapping history targets and temporal task blocks are not independent trials. Error proxies include current outcome. Programmed probabilities are not subjective expectations.',
                    history_count_fraction='Reward count and fraction differ only by scale; their R² is identical.')
    OmegaConf.save(OmegaConf.create(settings), output / 'config.yaml')
    plot_results(scores, predictions, output)
    print(f'Saved probes: {output}', flush=True)
