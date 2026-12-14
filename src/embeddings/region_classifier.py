"""Calibrated binary anatomical readouts of frozen recording-mean embeddings."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, precision_score,
                             recall_score, roc_auc_score, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from src.data.io import require_compute, resolve


def load_embeddings(source):
    frame = pd.read_csv(source / 'pooled_coordinates.csv')
    if frame.global_unit_id.duplicated().any():
        raise ValueError('Duplicate recorded-unit identities')
    values = np.empty((len(frame), 128), dtype=np.float64)
    for recording, rows in frame.groupby('recording_id', sort=False):
        cache = source / 'cache' / recording
        units = pd.read_csv(cache / 'units.csv')
        if units.global_unit_id.duplicated().any():
            raise ValueError(f'Duplicate cache identities: {recording}')
        indices = pd.Series(np.arange(len(units)), index=units.global_unit_id).loc[rows.global_unit_id].to_numpy()
        with np.load(cache / 'embeddings.npz') as saved:
            np.testing.assert_array_equal(saved['source_unit_row'], units.source_unit_row)
            np.testing.assert_array_equal(saved['active_windows'][indices], rows.active_windows)
            np.testing.assert_array_equal(units.region.iloc[indices], rows.region)
            values[rows.index] = saved['embeddings'][indices]
    if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=1) == 0):
        raise ValueError('Nonfinite or zero embeddings')
    return frame, values


def fit_classifier(values, labels, cfg):
    """Select complexity and calibrate using only this fit's labeled training units."""
    folds = StratifiedKFold(cfg.inner_folds, shuffle=True, random_state=cfg.seed)
    pipeline = Pipeline([('normalize', Normalizer()), ('scale', StandardScaler()),
                         ('classifier', LogisticRegression(max_iter=3000, class_weight='balanced'))])
    candidates = [
        {'classifier': [LogisticRegression(max_iter=3000, class_weight='balanced', random_state=cfg.seed)],
         'classifier__C': list(cfg.regularization)},
        {'classifier': [SVC(kernel='rbf', class_weight='balanced', cache_size=512)],
         'classifier__C': list(cfg.regularization), 'classifier__gamma': list(cfg.rbf_gamma)},
    ]
    search = GridSearchCV(pipeline, candidates, scoring='average_precision', cv=folds,
                          n_jobs=1, error_score='raise').fit(values, labels)
    # Calibration restores the labeled population's prevalence after balanced fitting.
    # ensemble=False refits the selected pipeline on every supplied training unit.
    model = CalibratedClassifierCV(search.best_estimator_, method='sigmoid', cv=folds,
                                  ensemble=False, n_jobs=1).fit(values, labels)
    selection = {key: str(value) for key, value in search.best_params_.items()}
    selection['inner_average_precision'] = float(search.best_score_)
    return model, selection


def metrics(labels, probability, threshold):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(labels)) == 2
    return dict(units=len(labels), positives=int(labels.sum()), prevalence=float(labels.mean()),
                roc_auc=roc_auc_score(labels, probability) if both else np.nan,
                average_precision=average_precision_score(labels, probability) if both else np.nan,
                balanced_accuracy=balanced_accuracy_score(labels, predicted) if both else np.nan,
                precision=precision_score(labels, predicted, zero_division=0),
                recall=recall_score(labels, predicted, zero_division=0),
                brier_score=brier_score_loss(labels, probability),
                true_negative=int(tn), false_positive=int(fp), false_negative=int(fn), true_positive=int(tp))


def prediction_categories(cp, acb, threshold):
    return np.select([(cp >= threshold) & (acb >= threshold), cp >= threshold, acb >= threshold],
                     ['Ambiguous: CP and ACB', 'CP candidate', 'ACB candidate'], default='Other candidate')


def plot_results(known, unknown, metric_frame, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, target in zip(axes, cfg.targets):
        truth = known.region.eq(target)
        for scheme, label in [('neuron_cv', 'Held-out neuron labels'), ('recording_cv', 'Held-out recording labels')]:
            probability = known[f'{target.lower()}_{scheme}_probability']
            precision, recall, _ = precision_recall_curve(truth, probability)
            row = metric_frame.query('target == @target and scheme == @scheme and fold == "pooled"').iloc[0]
            ax.plot(recall, precision, label=f'{label}: AP {row.average_precision:.3f}')
        ax.axhline(truth.mean(), linestyle='--', color='gray', label=f'Prevalence {truth.mean():.3f}')
        ax.set(xlabel='Recall', ylabel='Precision', title=f'{target} versus other regions', xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=9)
    fig.suptitle('Region readout validation · labels held out; encoder pretrained on all recordings')
    fig.tight_layout()
    fig.savefig(output / 'classifier_validation.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    order = np.random.default_rng(cfg.seed).permutation(len(unknown))
    points = unknown.iloc[order]
    for ax, target in zip(axes[:2], cfg.targets):
        scatter = ax.scatter(points.umap_1, points.umap_2, c=points[f'{target.lower()}_probability'],
                             cmap='viridis', vmin=0, vmax=1, s=8, linewidths=0)
        fig.colorbar(scatter, ax=ax, label=f'Estimated P({target})', shrink=.65)
        ax.set_title(f'{target} classifier')
    colors = {'CP candidate': '#2575b5', 'ACB candidate': '#e88b29',
              'Other candidate': '#a4abb3', 'Ambiguous: CP and ACB': '#8c4ca8'}
    axes[2].scatter(points.umap_1, points.umap_2, c=points.predicted_region.map(colors), s=8, linewidths=0)
    counts = points.predicted_region.value_counts()
    axes[2].legend(handles=[Line2D([], [], marker='o', linestyle='', color=color,
                                   label=f'{label}: {counts.get(label, 0):,}') for label, color in colors.items()],
                   loc='upper center', bbox_to_anchor=(.5, -.04), frameon=False, fontsize=9)
    axes[2].set_title(f'Candidate calls · threshold {cfg.probability_threshold:g}')
    for ax in axes:
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[], aspect='equal')
    fig.suptitle(f'{len(unknown):,} unknown-region units · predictions on the existing pooled UMAP', fontsize=17)
    fig.text(.04, .015, 'Classifiers use 128D embeddings, not UMAP coordinates. Estimates are calibrated on known regions; unknown-recording calibration is unverified.', fontsize=10)
    fig.subplots_adjust(left=.04, right=.98, top=.87, bottom=.22, wspace=.25)
    fig.savefig(output / 'unknown_region_predictions.png', dpi=170)
    plt.close(fig)


def run(cfg):
    require_compute()
    if list(cfg.targets) != ['CP', 'ACB'] or not 0 < cfg.probability_threshold < 1:
        raise ValueError('Expected CP and ACB targets and a probability threshold in (0, 1)')
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'fitted_classifiers.joblib').exists():
        raise FileExistsError(f'Completed classifiers already exist: {output}')
    OmegaConf.save(cfg, output / 'config.yaml')
    frame, embeddings = load_embeddings(source)
    labeled = frame.region.ne('Region unavailable').to_numpy()
    known = frame.loc[labeled].copy().reset_index(drop=True)
    unknown = frame.loc[~labeled].copy().reset_index(drop=True)
    values = embeddings[labeled]
    if not len(unknown):
        raise ValueError('No unknown-region units to predict')
    print(f'{len(known)} labeled units, {len(unknown)} unknown; embeddings {values.shape[1]}D', flush=True)
    metric_rows, selections, models = [], [], {}
    for target in cfg.targets:
        truth = known.region.eq(target).astype(int).to_numpy()
        if np.bincount(truth).min() < max(cfg.folds, cfg.inner_folds) * 2:
            raise ValueError(f'Insufficient class support for {target}')
        schemes = {
            'neuron_cv': StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed).split(values, truth),
            'recording_cv': LeaveOneGroupOut().split(values, truth, known.recording_id),
        }
        for scheme, splits in schemes.items():
            probability = np.full(len(known), np.nan)
            fold_ids = np.full(len(known), -1, dtype=int)
            for fold, (train, test) in enumerate(splits):
                model, selected = fit_classifier(values[train], truth[train], cfg)
                probability[test] = model.predict_proba(values[test])[:, 1]
                fold_ids[test] = fold
                selections.append(dict(target=target, scheme=scheme, fold=str(fold), **selected))
                metric_rows.append(dict(target=target, scheme=scheme, fold=str(fold),
                                        recording_id=known.recording_id.iloc[test[0]] if scheme == 'recording_cv' else '',
                                        **metrics(truth[test], probability[test], cfg.probability_threshold)))
                print(f'{target}: {scheme} fold {fold + 1} complete', flush=True)
            if not np.isfinite(probability).all() or np.any(fold_ids < 0):
                raise ValueError('Incomplete held-out predictions')
            known[f'{target.lower()}_{scheme}_probability'] = probability
            known[f'{target.lower()}_{scheme}_fold'] = fold_ids
            metric_rows.append(dict(target=target, scheme=scheme, fold='pooled', recording_id='',
                                    **metrics(truth, probability, cfg.probability_threshold)))
        model, selected = fit_classifier(values, truth, cfg)
        models[target] = model
        selections.append(dict(target=target, scheme='final_all_labeled', fold='all', **selected))
        unknown[f'{target.lower()}_probability'] = model.predict_proba(embeddings[~labeled])[:, 1]
        print(f'{target}: final classifier fitted on all {len(known)} labeled units', flush=True)

    for target in cfg.targets:
        unknown[f'{target.lower()}_positive'] = unknown[f'{target.lower()}_probability'] >= cfg.probability_threshold
    unknown['predicted_region'] = prediction_categories(unknown.cp_probability, unknown.acb_probability,
                                                       cfg.probability_threshold)
    metric_frame = pd.DataFrame(metric_rows)
    metric_frame.to_csv(output / 'validation_metrics.csv', index=False)
    pd.DataFrame(selections).to_csv(output / 'model_selection.csv', index=False)
    known.to_csv(output / 'known_region_heldout_predictions.csv', index=False)
    unknown.to_csv(output / 'unknown_region_predictions.csv', index=False)
    counts = unknown.groupby(['recording_id', 'predicted_region']).size().unstack(fill_value=0)
    counts.to_csv(output / 'predictions_by_recording.csv')
    joblib.dump(dict(models=models, threshold=float(cfg.probability_threshold), feature_source=str(source),
                     training_unit_ids=known.global_unit_id.tolist(), config=OmegaConf.to_container(cfg)),
                output / 'fitted_classifiers.joblib')
    plot_results(known, unknown, metric_frame, cfg, output)
    summary = metric_frame.loc[metric_frame.fold.eq('pooled'),
                               ['target', 'scheme', 'roc_auc', 'average_precision', 'balanced_accuracy', 'precision', 'recall']]
    comparison = summary.pivot(index='target', columns='scheme', values='roc_auc')
    validation_note = ' '.join(
        f'{target}: held-out-neuron AUC {comparison.loc[target, "neuron_cv"]:.3f}; '
        f'held-out-recording AUC {comparison.loc[target, "recording_cv"]:.3f}.' for target in cfg.targets)
    page = ['<!doctype html><meta charset="utf-8"><title>CP and ACB region predictions</title>',
            '<body style="font:16px/1.6 system-ui;max-width:1400px;margin:30px auto;padding:20px">',
            '<h1>CP and ACB classifiers</h1>',
            f'<p>Final classifiers fitted on all {len(known):,} known-region units and applied to {len(unknown):,} unknown units. '
            'Anatomical source labels are unchanged. Inputs are 128D recording-mean embeddings; UMAP is used only to display predictions.</p>',
            '<p>Nested label cross-validation selects between regularized logistic regression and RBF SVM using average precision. '
            'Normalization and scaling occur inside each fit. Sigmoid calibration uses training-label folds. '
            'Final calibrated pipelines refit on all known units. The encoder was pretrained on all recordings; '
            'held-out recording results test transfer of region labels within this dataset.</p>',
            '<p>Other includes every recorded non-target region, including broad atlas and fiber-tract labels. '
            'Unknown units are never negative training examples. The two probabilities are separate binary estimates and need not sum to one. '
            f'Calls use threshold {cfg.probability_threshold:g}; both positive is ambiguous, neither positive is Other candidate. '
            'Candidate calls are predictions, not anatomical assignments. Calibration and class prevalence may differ in unknown recordings.</p>',
            f'<p><strong>Transfer check:</strong> {validation_note} '
            'Use the recording-level validation to assess how much confidence to place in predictions for recordings without labels.</p>',
            summary.to_html(index=False, float_format=lambda x: f'{x:.3f}'),
            '<img style="max-width:100%" src="classifier_validation.png">',
            '<img style="max-width:100%" src="unknown_region_predictions.png">',
            unknown.predicted_region.value_counts().rename_axis('Prediction').to_frame('Units').to_html(),
            '<p><a href="unknown_region_predictions.csv">Per-unit predictions</a> · '
            '<a href="predictions_by_recording.csv">Counts per recording</a> · '
            '<a href="known_region_heldout_predictions.csv">Held-out labeled-unit probabilities</a> · '
            '<a href="validation_metrics.csv">Validation metrics</a> · '
            '<a href="model_selection.csv">Selected models</a></p></body>']
    (output / 'index.html').write_text('\n'.join(page))
    print(summary.to_string(index=False), flush=True)
    print(unknown.predicted_region.value_counts().to_string(), flush=True)
    print(f'Completed: {output}', flush=True)
