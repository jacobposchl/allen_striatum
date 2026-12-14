"""Nested grouped D1/D2 probes of residual nuCLR embeddings and waveforms."""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CORE_WAVEFORMS = ['repolarization_slope', 'recovery_slope', 'exp_decay', 'spread',
                  'num_negative_peaks', 'num_positive_peaks', 'amplitude', 'amplitude_median']
EXTRA_WAVEFORMS = ['waveform_duration_ms', 'half_width', 'peak_trough_ratio']
REGULARIZATION = (0.001, 0.01, 0.1, 1.0, 10.0)
PRIMARY = ('Embeddings', 'Waveforms', 'Combined')


def grouped_splits(labels, groups, folds=3):
    """Find a deterministic grouped partition with both classes in each fold."""
    for seed in range(17, 37):
        parts = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(labels, labels, groups))
        if all(len(np.unique(labels[a])) == 2 and len(np.unique(labels[b])) == 2 for a, b in parts):
            return parts
    raise ValueError('Cannot construct grouped folds containing both classes')


def prepare_folds(values, labels, groups, outer, scheme):
    """Cache label-independent preprocessing fitted separately in every nested fold."""
    prepared = []
    for train, test in outer:
        if set(groups[train]) & set(groups[test]):
            raise ValueError('An outer group crosses training and test')
        transform = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
        train_values = transform.fit_transform(values[train])
        test_values = transform.transform(values[test])
        inner = (list(LeaveOneGroupOut().split(labels[train], labels[train], groups[train]))
                 if scheme == 'Animal' else grouped_splits(labels[train], groups[train], 3))
        nested = []
        for inner_train, inner_test in inner:
            a, b = train[inner_train], train[inner_test]
            if set(groups[a]) & set(groups[b]) or len(np.unique(labels[a])) != 2 or len(np.unique(labels[b])) != 2:
                raise ValueError('Invalid inner grouped split')
            scaler = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
            nested.append((a, b, scaler.fit_transform(values[a]), scaler.transform(values[b])))
        prepared.append((train, test, train_values, test_values, nested))
    return prepared


def fit_predict(train_values, train_labels, test_values, c):
    model = LogisticRegression(C=c, l1_ratio=0, class_weight='balanced', solver='lbfgs',
                               max_iter=5000, random_state=17)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(train_values, train_labels)
    return model.predict_proba(test_values)[:, 1]


def evaluate(prepared, labels):
    probabilities = np.full(len(labels), np.nan)
    fold_ids = np.full(len(labels), -1)
    rows = []
    for fold, (train, test, train_values, test_values, inner) in enumerate(prepared):
        validation = []
        for c in REGULARIZATION:
            scores = [roc_auc_score(labels[b], fit_predict(xa, labels[a], xb, c))
                      for a, b, xa, xb in inner]
            validation.append(np.mean(scores))
        best = int(np.argmax(validation))
        c = REGULARIZATION[best]
        score = fit_predict(train_values, labels[train], test_values, c)
        if np.isfinite(probabilities[test]).any():
            raise ValueError('Neuron tested more than once')
        probabilities[test], fold_ids[test] = score, fold
        rows.append(dict(fold=fold, train_units=len(train), test_units=len(test),
                         test_d1=int(labels[test].sum()), test_d2=int((labels[test] == 0).sum()),
                         selected_C=c, inner_mean_auc=validation[best],
                         auc=roc_auc_score(labels[test], score),
                         balanced_accuracy=balanced_accuracy_score(labels[test], score >= .5)))
    if not np.isfinite(probabilities).all() or (fold_ids < 0).any():
        raise ValueError('Missing held-out prediction')
    return probabilities, fold_ids, rows


def group_scores(labels, probabilities, groups):
    rows = []
    for group in np.unique(groups):
        selected = groups == group
        both = len(np.unique(labels[selected])) == 2
        rows.append(dict(group=str(group), neurons=int(selected.sum()), d1=int(labels[selected].sum()),
                         d2=int((labels[selected] == 0).sum()), both_classes=both,
                         auc=roc_auc_score(labels[selected], probabilities[selected]) if both else np.nan,
                         balanced_accuracy=balanced_accuracy_score(labels[selected], probabilities[selected] >= .5) if both else np.nan))
    return rows


def permutation_score(seed, prepared, labels, sessions, scoring_groups):
    rng = np.random.default_rng(seed)
    shuffled = labels.copy()
    for session in np.unique(sessions):
        rows = np.flatnonzero(sessions == session)
        shuffled[rows] = rng.permutation(labels[rows])
    probabilities, _, _ = evaluate(prepared, shuffled)
    scores = pd.DataFrame(group_scores(shuffled, probabilities, scoring_groups))
    return dict(seed=seed, macro_group_auc=scores.auc.mean(),
                pooled_auc=roc_auc_score(shuffled, probabilities))


def run(components, output, permutations=99, jobs=4):
    from src.embeddings.cell_type_probe_plots import plot
    components, output = Path(components), Path(output)
    frame = pd.read_csv(components/'neuron_coordinates.csv', dtype={'animal': str})
    features = pd.read_csv(components/'feature_screen/neuron_features.csv')
    keys = ['recording_id', 'source_unit_row']
    pd.testing.assert_frame_equal(frame[keys], features[keys])
    if frame[keys].duplicated().any() or not frame.stage.eq('Session + rate').all():
        raise ValueError('Expected uniquely identified joint-residual neurons')
    with np.load(components.parent/'cache/residual_embeddings.npz') as saved:
        embeddings = saved['Rate-matched_Session + rate'].astype(float)
    if embeddings.shape != (len(frame), 128) or not np.isfinite(embeddings).all():
        raise ValueError('Invalid full-dimensional residual embeddings')
    keep = frame.label.isin(['D1', 'D2']).to_numpy()
    tagged = frame.loc[keep].reset_index(drop=True)
    waveform = features.loc[keep, CORE_WAVEFORMS+EXTRA_WAVEFORMS].to_numpy(float)
    if np.isfinite(waveform[:, :len(CORE_WAVEFORMS)]).mean(0).min() < .95:
        raise ValueError('Core waveform features require at least 95% tagged-neuron coverage')
    core = waveform[:, :len(CORE_WAVEFORMS)]
    values = {'Embeddings': embeddings[keep], 'Waveforms': core,
              'Combined': np.c_[embeddings[keep], core],
              'Expanded waveforms': waveform, 'Combined expanded': np.c_[embeddings[keep], waveform],
              'Missingness only': (~np.isfinite(waveform)).astype(float)}
    labels = tagged.label.eq('D1').to_numpy(int)
    sessions, animals = tagged.recording_id.to_numpy(), tagged.animal.to_numpy()
    groups = {'Session': sessions, 'Animal': animals}
    splits = {'Session': grouped_splits(labels, sessions, 5),
              'Animal': list(LeaveOneGroupOut().split(labels, labels, animals))}
    output.mkdir(parents=True, exist_ok=False)
    pd.crosstab([tagged.animal, tagged.recording_id], tagged.label).to_csv(output/'tagged_counts.csv')
    pd.DataFrame({'feature': CORE_WAVEFORMS+EXTRA_WAVEFORMS,
                  'tagged_coverage': np.isfinite(waveform).mean(0),
                  'core_feature': [True]*len(CORE_WAVEFORMS)+[False]*len(EXTRA_WAVEFORMS)}).to_csv(output/'waveform_coverage.csv', index=False)
    predictions, fold_rows, group_rows, summaries, per_session = [], [], [], [], []
    combined_prepared = {}
    for scheme, outer in splits.items():
        for name, matrix in values.items():
            prepared = prepare_folds(matrix, labels, groups[scheme], outer, scheme)
            probability, folds, rows = evaluate(prepared, labels)
            scores = pd.DataFrame(group_scores(labels, probability, groups[scheme]))
            group_rows.append(scores.assign(model=name, scheme=scheme))
            per_session.append(pd.DataFrame(group_scores(labels, probability, sessions)).assign(model=name, scheme=scheme))
            fold_rows.extend(dict(model=name, scheme=scheme, **row) for row in rows)
            predictions.append(tagged[keys+['animal', 'session_label', 'label', 'ccf_acronym']].assign(
                model=name, scheme=scheme, fold=folds, p_d1=probability,
                predicted_label=np.where(probability >= .5, 'D1', 'D2')))
            summaries.append(dict(model=name, scheme=scheme, neurons=len(labels),
                                  scored_groups=int(scores.both_classes.sum()),
                                  macro_group_auc=scores.auc.mean(),
                                  macro_group_balanced_accuracy=scores.balanced_accuracy.mean(),
                                  mean_fold_auc=np.mean([r['auc'] for r in rows]),
                                  pooled_auc=roc_auc_score(labels, probability),
                                  pooled_balanced_accuracy=balanced_accuracy_score(labels, probability >= .5)))
            if name == 'Combined':
                combined_prepared[scheme] = prepared
            print(f'{scheme}, {name}: group-mean AUC={scores.auc.mean():.3f}; '
                  f'pooled AUC={summaries[-1]["pooled_auc"]:.3f}; balanced accuracy='
                  f'{summaries[-1]["pooled_balanced_accuracy"]:.3f}', flush=True)
    summary = pd.DataFrame(summaries)
    prediction_table = pd.concat(predictions, ignore_index=True)
    scores = pd.concat(group_rows, ignore_index=True)
    summary.to_csv(output/'summary_metrics.csv', index=False)
    prediction_table.to_csv(output/'held_out_predictions.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(output/'fold_metrics.csv', index=False)
    scores.to_csv(output/'held_out_group_metrics.csv', index=False)
    pd.concat(per_session).to_csv(output/'within_session_metrics.csv', index=False)
    null_tables, null_tests = [], []
    if permutations < 1:
        raise ValueError('At least one within-session permutation is required')
    for scheme, prepared in combined_prepared.items():
        print(f'{scheme}: {permutations} within-session label shuffles, including inner regularization selection', flush=True)
        rows = []
        for start in range(0, permutations, 20):
            batch = Parallel(n_jobs=jobs)(delayed(permutation_score)(1000+i, prepared, labels, sessions, groups[scheme])
                                          for i in range(start, min(start+20, permutations)))
            rows.extend(batch)
            print(f'  Completed {len(rows)}/{permutations} shuffles', flush=True)
        null = pd.DataFrame(rows).assign(scheme=scheme)
        null_tables.append(null)
        observed = summary.query('model == "Combined" and scheme == @scheme').macro_group_auc.iloc[0]
        null_tests.append(dict(scheme=scheme, model='Combined', observed_macro_group_auc=observed,
                               null_mean_auc=null.macro_group_auc.mean(),
                               null_p025=null.macro_group_auc.quantile(.025),
                               null_p975=null.macro_group_auc.quantile(.975),
                               permutations=permutations,
                               permutation_p=(1+(null.macro_group_auc >= observed).sum())/(1+permutations)))
    null = pd.concat(null_tables, ignore_index=True)
    tests = pd.DataFrame(null_tests)
    null.to_csv(output/'within_session_permutations.csv', index=False)
    tests.to_csv(output/'permutation_summary.csv', index=False)
    plot(summary, scores, prediction_table, null, tests, output)
    (output/'methods.txt').write_text(
        f'Input: {components.resolve()}\n'
        '198 tagged neurons (124 D1, 74 D2); untagged excluded. CP/ACB, nonmissing drift, SUA/MUA, no default_qc filter.\n'
        'Features: full 128D saved rate-matched nuCLR joint session + rate residuals; no UMAP coordinates or PCA truncation.\n'
        'Core waveform features: '+', '.join(CORE_WAVEFORMS)+'.\n'
        'Expanded waveform features also include: '+', '.join(EXTRA_WAVEFORMS)+'.\n'
        'Core coverage >=95% per field in tagged neurons. Expanded fields are missing in 91/198 neurons, concentrated by session.\n'
        'Missingness-only control uses availability of all 11 waveform fields. No optotagging-response features, IDs, or anatomy enter the probes.\n'
        'Classifier: balanced L2 logistic regression, threshold .5, seed17; C selected from .001,.01,.1,1,10 on inner mean ROC AUC.\n'
        'Median imputation without missingness indicators and feature standardization fitted on training data separately in every inner/outer fold.\n'
        'Session evaluation: 5 stratified grouped outer folds; 3 grouped inner folds. Animals can overlap session folds.\n'
        'Animal evaluation: leave-one-animal-out (4 outer, 3 inner folds). Outer and inner grouping are matched.\n'
        'Each neuron receives one outer held-out probability per model/scheme. No threshold tuning; no final untagged-neuron assignment.\n'
        'Primary AUC summary: mean within-held-out-group AUC (8 sessions with both labels, or all 4 animals).\n'
        'Single-class sessions still contribute to pooled metrics but cannot contribute a within-session AUC or balanced accuracy.\n'
        'Pooled AUC is also saved; cross-group probability offsets and cell-type proportions can affect it.\n'
        f'Combined-probe conditional null: {permutations} within-session label permutations, preserving every session/animal class count.\n'
        'Full inner C selection repeated for each permutation; label-independent scaler caches are reused. P=(1+null>=observed)/(1+permutations).\n'
        'Permutation p-values are exploratory and unadjusted across the two evaluation schemes.\n'
        'nuCLR pretraining and label-free joint residualization previously used the full cohort, including held-out recordings.\n'
        'This evaluates held-out D1/D2 labels conditional on a fixed, transductively normalized representation; not a fully unseen-animal encoder test.\n'
        'Four animals and some very small groups limit precision. Missing waveforms remain missing until fold-local imputation.\n')
    print(summary.to_string(index=False), flush=True)
    print(tests.to_string(index=False), flush=True)
    print(f'Completed D1/D2 decoding: {output}', flush=True)
