"""Nested blocked prediction of next choice from population response shape."""
from itertools import product
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from src.data.io import resolve, require_compute
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shape_next_choice_data import prepare_recording


def loss(y, probability):
    p = np.clip(probability, 1e-8, 1 - 1e-8)
    return -y * np.log(p) - (1 - y) * np.log1p(-p)


def blocked_splits(rows, folds, block_size, guard, rng):
    """Rotate intact original-trial blocks, purging overlapping label/history support."""
    blocks = rows // block_size
    shuffled = rng.permutation(np.unique(blocks))
    assignments = {b: i % folds for i, b in enumerate(shuffled)}
    fold_ids = np.array([assignments[b] for b in blocks])
    for fold in range(folds):
        test = np.flatnonzero(fold_ids == fold)
        if not len(test):
            continue
        distance = np.abs(rows[:, None] - rows[test][None]).min(axis=1)
        train = np.flatnonzero((fold_ids != fold) & (distance > guard))
        yield train, test


def transformed_features(behavior, activity, shapes, train, test, dimensions, seed):
    base = StandardScaler().fit(behavior[train])
    rate = StandardScaler().fit(activity[train])
    b_train, b_test = base.transform(behavior[train]), base.transform(behavior[test])
    r_train = np.c_[b_train, rate.transform(activity[train])]
    r_test = np.c_[b_test, rate.transform(activity[test])]
    n = min(max(dimensions), len(train) - 1, shapes.shape[1])
    pca = PCA(n_components=n, svd_solver='randomized', random_state=seed).fit(shapes[train])
    s_train, s_test = pca.transform(shapes[train]), pca.transform(shapes[test])
    scale = StandardScaler().fit(s_train)
    s_train, s_test = scale.transform(s_train), scale.transform(s_test)
    result = {('behavior', 0): (b_train, b_test), ('rate', 0): (r_train, r_test)}
    for dim in dimensions:
        result[('shape', dim)] = (np.c_[r_train, s_train[:, :dim]], np.c_[r_test, s_test[:, :dim]])
    return result


def logistic(x_train, y_train, x_test, c):
    if len(np.unique(y_train)) < 2:
        return np.full(len(x_test), (y_train.sum() + 1) / (len(y_train) + 2))
    model = LogisticRegression(C=float(c), max_iter=1500, tol=1e-6).fit(x_train, y_train)
    if model.n_iter_[0] == 1500:
        raise RuntimeError('Logistic regression did not converge')
    return model.predict_proba(x_test)[:, 1]


def evaluate(behavior, activity, shapes, rows, y, cfg, seed):
    rng = np.random.default_rng(seed)
    predictions, tuning = [], []
    candidates = [(model, dim, c) for model, dim in [('behavior', 0), ('rate', 0)] +
                  [('shape', dim) for dim in cfg.shape_dimensions] for c in cfg.regularization_c]
    for repeat in range(cfg.cv_repeats):
        for fold, (train, test) in enumerate(blocked_splits(rows, cfg.outer_folds,
                cfg.cv_block_trials, cfg.history_lags + 1, rng)):
            scores = {key: [] for key in candidates}
            for inner_train, inner_test in blocked_splits(rows[train], cfg.inner_folds,
                    cfg.cv_block_trials, cfg.history_lags + 1, rng):
                fit, validation = train[inner_train], train[inner_test]
                if len(fit) < 20:
                    raise ValueError('Too few training transitions after history purging')
                features = transformed_features(behavior, activity, shapes, fit, validation,
                                                cfg.shape_dimensions, seed)
                for key in candidates:
                    model, dim, c = key
                    a, b = features[(model, dim)]
                    scores[key].extend(loss(y[validation], logistic(a, y[fit], b, c)))
            best = {name: min([key for key in candidates if key[0] == name],
                              key=lambda key: np.mean(scores[key])) for name in ['behavior', 'rate', 'shape']}
            features = transformed_features(behavior, activity, shapes, train, test, cfg.shape_dimensions, seed)
            probabilities = {'constant': np.full(len(test), (y[train].sum() + 1) / (len(train) + 2))}
            for name, key in best.items():
                a, b = features[key[:2]]
                probabilities[name] = logistic(a, y[train], b, key[2])
                tuning.append(dict(repeat=repeat, fold=fold, model=name, dimensions=key[1],
                                   c=key[2], inner_loss=np.mean(scores[key]), train_trials=len(train),
                                   test_trials=len(test)))
            for j, index in enumerate(test):
                predictions.append(dict(index=index, source_trial_row=rows[index], repeat=repeat, fold=fold,
                                        target_right=y[index], **{name: p[j] for name, p in probabilities.items()}))
    return pd.DataFrame(predictions), pd.DataFrame(tuning)


def summarize_predictions(predictions, chosen, cfg, rng):
    results = []
    current_right = chosen.animal_response.to_numpy(int)[predictions['index'].to_numpy(int)]
    predictions['target_switch'] = (predictions.target_right.to_numpy() != current_right).astype(int)
    trial = predictions[['index', 'source_trial_row', 'target_right']].drop_duplicates().sort_values('index')
    for model in ['constant', 'behavior', 'rate', 'shape']:
        predictions[f'{model}_loss'] = loss(predictions.target_right.to_numpy(), predictions[model].to_numpy())
        # Average losses, not predictions: this evaluates the fitted models without an ensemble advantage.
        trial[f'{model}_loss'] = predictions.groupby('index')[f'{model}_loss'].mean().reindex(trial['index']).to_numpy()
        auc = predictions.groupby('repeat').apply(lambda g: roc_auc_score(g.target_right, g[model]), include_groups=False).mean()
        balanced = predictions.groupby('repeat').apply(
            lambda g: balanced_accuracy_score(g.target_right, g[model] >= .5), include_groups=False).mean()
        predictions[f'{model}_switch_probability'] = np.where(current_right, 1 - predictions[model], predictions[model])
        switch_auc = predictions.groupby('repeat').apply(
            lambda g: roc_auc_score(g.target_switch, g[f'{model}_switch_probability']), include_groups=False).mean()
        results.append(dict(model=model, log_loss=trial[f'{model}_loss'].mean(), auc=auc,
                            balanced_accuracy=balanced, switch_auc=switch_auc))
    trial['shape_gain_nats'] = trial.rate_loss - trial.shape_loss
    trial['rate_gain_nats'] = trial.behavior_loss - trial.rate_loss
    trial['behavior_gain_nats'] = trial.constant_loss - trial.behavior_loss
    trial['condition'] = chosen.condition.to_numpy()
    trial['current_right'] = chosen.animal_response.to_numpy(int)
    trial['target_switch'] = chosen.target_switch.to_numpy()
    block = trial.source_trial_row.to_numpy() // cfg.cv_block_trials
    groups = [trial.loc[block == b, 'shape_gain_nats'].to_numpy() for b in np.unique(block)]
    sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    draws = rng.integers(len(groups), size=(cfg.bootstrap_repeats, len(groups)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    interval = dict(shape_gain_nats=trial.shape_gain_nats.mean(),
                    gain_ci_low=np.quantile(boot, .025), gain_ci_high=np.quantile(boot, .975),
                    rate_gain_nats=trial.rate_gain_nats.mean(), behavior_gain_nats=trial.behavior_gain_nats.mean())
    return pd.DataFrame(results), trial, interval


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    filters = load_unit_filters()
    source_cfg = OmegaConf.load(resolve(cfg.cohort_config))
    if source_cfg.unit_filters != filters:
        raise ValueError('Source cohort filter mismatch')
    units = pd.read_csv(resolve(cfg.cohort))
    all_predictions, all_trials, all_metrics, all_tuning, records = [], [], [], [], []
    for index, (recording, cohort) in enumerate(units.groupby('recording_file', sort=True)):
        seed = cfg.seed + index
        rng = np.random.default_rng(seed)
        identity = dict(recording_file=recording, animal=int(cohort.animal.iloc[0]))
        with Recording(resolve(cfg.recording_root) / (recording + '.h5')) as rec:
            chosen, behavior, activity, shapes, perf, audit = prepare_recording(rec, cohort, cfg, rng)
        row = dict(**identity, **perf, **audit)
        y, rows = chosen.target_right.to_numpy(int), chosen.source_trial_row.to_numpy(int)
        if len(chosen) < cfg.minimum_trials or np.bincount(y, minlength=2).min() < cfg.minimum_class_trials:
            records.append(dict(**row, status='insufficient transitions or choices'))
            continue
        print(f'{recording}: {len(y)} transitions, {len(cohort)} units; nested prediction.', flush=True)
        predictions, tuning = evaluate(behavior.to_numpy(), activity, shapes, rows, y, cfg, seed)
        metrics, trial, interval = summarize_predictions(predictions, chosen, cfg, rng)
        records.append(dict(**row, **interval, status='evaluated'))
        all_predictions.append(predictions.assign(**identity))
        all_trials.append(trial.assign(**identity))
        all_metrics.append(metrics.assign(**identity))
        all_tuning.append(tuning.assign(**identity))
        pd.DataFrame(records).to_csv(output / 'recording_results.csv', index=False)
        print(f'  Shape gain: {interval["shape_gain_nats"]:.4f} nats/choice.', flush=True)
    records = pd.DataFrame(records)
    metrics, trial = pd.concat(all_metrics), pd.concat(all_trials)
    pd.concat(all_predictions).to_csv(output / 'heldout_predictions.csv', index=False)
    pd.concat(all_tuning).to_csv(output / 'selected_parameters.csv', index=False)
    trial.to_csv(output / 'trial_gains.csv', index=False)
    metrics.to_csv(output / 'model_metrics.csv', index=False)
    animals = records[records.status == 'evaluated'].groupby('animal').agg(
        recordings=('recording_file', 'size'), transitions=('eligible_transitions', 'sum'),
        shape_gain_nats=('shape_gain_nats', 'mean'), rate_gain_nats=('rate_gain_nats', 'mean'),
        response_fraction=('response_fraction', 'mean'), reward_vs_random_ratio=('reward_vs_random_ratio', 'mean'))
    animals.to_csv(output / 'animal_results.csv')
    values = animals.shape_gain_nats.to_numpy()
    rng = np.random.default_rng(cfg.seed)
    boot = rng.choice(values, size=(cfg.bootstrap_repeats, len(values)), replace=True).mean(axis=1)
    signs = np.array(list(product([-1, 1], repeat=len(values))))
    p = np.mean(np.abs((signs * values).mean(axis=1)) >= abs(values.mean()) - 1e-12)
    summary = dict(equal_animal_shape_gain_nats=float(values.mean()),
                   animal_bootstrap_ci_low=float(np.quantile(boot, .025)),
                   animal_bootstrap_ci_high=float(np.quantile(boot, .975)),
                   animal_signflip_two_sided_p=float(p), animals=len(animals),
                   recordings=len(metrics.recording_file.unique()), transitions=len(trial))
    pd.DataFrame([summary]).to_csv(output / 'population_summary.csv', index=False)
    cfg.unit_filters = filters
    cfg.resolved = dict(target='Immediate next original trial choice; both trials responded with known outcome',
        shapes='Observed 50-ms counts; 20 nonconstant DCT coefficients per unit; L2 normalized per unit/trial; train-only population PCA',
        controls=list(behavior.columns) + ['per-unit log mean rate', 'per-unit log temporal modulation amplitude'],
        validation='Nested rotating 25-trial blocks within recording; six-row purge; separate model per recording',
        inference='Equal recordings within animal, equal animals; animal bootstrap and exact animal sign flips; recording intervals resample heldout 25-trial losses without refitting',
        performance='Same recorded baiting/random-number schedule; random left/right choices at actual response opportunities; fixed realized schedule, not an optimal-policy efficiency or subjective expectation',
        interpretation='Next-choice association conditional on current response; not a causal or mechanistic updating test')
    OmegaConf.save(cfg, output / 'config.yaml')
    from src.experiments.responses.shape_next_choice_plot import plot_results
    plot_results(records, metrics, animals, output)
    print(pd.DataFrame([summary]).to_string(index=False), flush=True)
