"""Fixed, animal-held-out D1 classifier and recording-conditional controls."""
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.experiments.tuning.waveform_tag_cohort import (
    ALL, COMMON, CP, KEY, MICE, STRATA, WAVE, XYZ, counts, require,
)


SEED = 20261221
SHUFFLES = 999
MODEL = dict(C=1., solver='lbfgs', class_weight='balanced', fit_intercept=True,
             max_iter=2000, tol=1e-9, random_state=SEED)
THRESHOLD = .5


def roster(data, expected):
    folds = []
    visits = np.zeros(len(data), dtype=int)
    require(sorted(data.animal.unique()) == MICE and data[KEY].is_unique, 'Invalid roster')
    y = data.d1.to_numpy()
    for mouse, test_counts in zip(MICE, expected):
        held = data.animal.eq(mouse).to_numpy()
        train, test = np.flatnonzero(~held), np.flatnonzero(held)
        for field in ['animal', 'session', 'recording', KEY]:
            require(set(data[field].iloc[train]).isdisjoint(data[field].iloc[test]),
                    f'Train/test overlap: {field}')
        train_counts = tuple(np.sum(expected, axis=0) - test_counts)
        require(counts(y[test]) == test_counts and counts(y[train]) == train_counts
                and min(test_counts) > 0 and min(train_counts) > 0, f'Counts changed: {mouse}')
        visits[test] += 1
        folds.append((mouse, train, test))
    require(np.all(visits == 1), 'Each unit must be tested exactly once')
    return folds


def score(y, prob):
    """Count every positive-negative pair once, splitting score ties evenly."""
    pos = y == 1
    require(pos.any() and (~pos).any() and np.isfinite(prob).all(), 'Invalid evaluation group')
    pred = prob >= THRESHOLD
    tp, fp = int(pred[pos].sum()), int(pred[~pos].sum())
    fn, tn = int(pos.sum()) - tp, int((~pos).sum()) - fp
    delta = prob[pos, None] - prob[~pos]
    auc = ((delta > 0).sum() + .5 * (delta == 0).sum()) / delta.size
    return dict(auc=float(auc), ba=.5 * (tp / (tp + fn) + tn / (tn + fp)),
                tp=tp, fn=fn, fp=fp, tn=tn)


def checked_score(y, prob):
    metrics = score(y, prob)
    np.testing.assert_array_equal(confusion_matrix(y, prob >= THRESHOLD, labels=[1, 0]).ravel(),
                                  [metrics[k] for k in ['tp', 'fn', 'fp', 'tn']])
    np.testing.assert_allclose([metrics['auc'], metrics['ba']],
                               [roc_auc_score(y, prob), balanced_accuracy_score(y, prob >= THRESHOLD)],
                               rtol=0, atol=1e-12)
    return metrics


def predict(x, y, folds, save=None):
    prob = np.full(len(y), np.nan)
    for mouse, train, test in folds:
        scaler = StandardScaler().fit(x[train])
        a, b = scaler.transform(x[train]), scaler.transform(x[test])
        # lbfgs defaults to L2 in the supported scikit-learn versions.
        estimator = LogisticRegression(**MODEL)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            estimator.fit(a, y[train])
        require(estimator.classes_.tolist() == [0, 1] and np.isnan(prob[test]).all(),
                'Class order or repeat prediction')
        prob[test] = estimator.predict_proba(b)[:, 1]
        if save is not None:
            np.testing.assert_allclose(scaler.mean_, x[train].mean(axis=0), atol=1e-12)
            np.testing.assert_allclose(scaler.var_, x[train].var(axis=0), atol=1e-12)
            n1, n2 = counts(y[train])
            w1, w2 = len(train) / (2 * n1), len(train) / (2 * n2)
            coef, intercept = estimator.coef_[0], float(estimator.intercept_[0])
            np.testing.assert_allclose(expit(b @ coef + intercept), prob[test], atol=1e-12)
            # Check the balanced L2 objective and unpenalized intercept independently.
            resid = (expit(a @ coef + intercept) - y[train]) * np.where(y[train], w1, w2)
            grad = np.r_[a.T @ resid + coef / MODEL['C'], resid.sum()] / len(train)
            require(np.max(np.abs(grad)) < 1e-5, 'Unexpected weighted L2 optimum')
            save[mouse] = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                               coef=coef.tolist(), intercept=intercept, weight_d1=w1, weight_d2=w2,
                               iterations=int(estimator.n_iter_[0]), max_gradient=float(abs(grad).max()))
    require(np.isfinite(prob).all() and ((0 <= prob) & (prob <= 1)).all(), 'Missing prediction')
    return prob


def compare(data):
    cp = data[data.region == 'CP'].reset_index(drop=True)
    common = data[~data.alternate_source].reset_index(drop=True)
    full_folds = roster(data, ALL)
    # Verify all prespecified splits before any fit.
    settings = [
        ('waveform', data, WAVE, full_folds),
        ('coordinates', data, XYZ, full_folds),
        ('cp_only', cp, WAVE, roster(cp, CP)),
        ('common_source', common, WAVE, roster(common, COMMON)),
        ('slopes_amplitude', data, WAVE[3:], full_folds),
    ]
    print('Verified 162 unique tagged units, all features and fold assignments.', flush=True)
    metrics, predictions, models = [], [], {}
    for name, frame, features, folds in settings:
        models[name] = dict(features=features, fits={})
        y = frame.d1.to_numpy()
        prob = predict(frame[features].to_numpy(float), y, folds, models[name]['fits'])
        predictions.append(frame[[KEY, 'animal', 'recording', 'label']].assign(
            model=name, probability_d1=prob, predicted=np.where(prob >= THRESHOLD, 'D1', 'D2')))
        for mouse, train, test in folds:
            n1, n2 = counts(y[train])
            d1, d2 = counts(y[test])
            metrics.append(dict(model=name, mouse=mouse, train_d1=n1, train_d2=n2, test_d1=d1,
                                test_d2=d2, **checked_score(y[test], prob[test])))
    predictions = pd.concat(predictions, ignore_index=True)
    require(not predictions.duplicated(['model', KEY]).any(), 'Repeated test key')
    return pd.DataFrame(metrics), predictions, models, full_folds


def matched_scores(data, predictions):
    rows = []
    for name in ['waveform', 'coordinates']:
        probs = predictions.loc[predictions.model == name, [KEY, 'probability_d1']]
        held = data.merge(probs, on=KEY, how='left', validate='one_to_one')
        for keys, g in held.groupby(['animal'] + STRATA):
            if g.d1.nunique() < 2:
                continue
            rows.append(dict(model=name, mouse=keys[0], recording=keys[1], region=keys[2],
                             sorting=keys[3], d1=int(g.d1.sum()), d2=int((1 - g.d1).sum()),
                             **checked_score(g.d1.to_numpy(), g.probability_d1.to_numpy())))
    groups = pd.DataFrame(rows)
    require(groups.groupby('model').size().eq(13).all(), 'Expected 13 comparable strata')
    means = groups.groupby(['model', 'mouse'])[['auc', 'ba']].mean()
    require(len(means) == 8, 'Missing mouse in stratified evaluation')
    return groups, means.reset_index()


def shuffle_control(data, folds, observed, check_budget):
    """Conditional randomization including all training and held-out labels."""
    rng = np.random.default_rng(SEED)
    x, y = data[WAVE].to_numpy(float), data.d1.to_numpy()
    blocks = list(data.groupby(STRATA, sort=True).indices.values())
    require(np.array_equal(np.sort(np.concatenate(blocks)), np.arange(len(y))), 'Incomplete strata')
    records = []
    for draw in range(SHUFFLES):
        if draw % 100 == 0:
            check_budget()
        shuffled = y.copy()
        for idx in blocks:
            shuffled[idx] = rng.permutation(y[idx])
            require(shuffled[idx].sum() == y[idx].sum(), 'Shuffle changed label counts')
        prob = predict(x, shuffled, folds)
        scores = [score(shuffled[test], prob[test]) for _, _, test in folds]
        records.append(dict(draw=draw, **{k: np.mean([s[k] for s in scores]) for k in ['auc', 'ba']}))
    null = pd.DataFrame(records)
    # Include arithmetic ties when averaging discrete mouse AUROCs.
    exceed = int((null.auc >= observed - 1e-12).sum())
    reference = {k: dict(mean=float(null[k].mean()), q025=float(null[k].quantile(.025)),
                         q975=float(null[k].quantile(.975))) for k in ['auc', 'ba']}
    reference.update(exceedances=exceed, p_upper_auc=(1 + exceed) / (1 + SHUFFLES))
    return null, reference
