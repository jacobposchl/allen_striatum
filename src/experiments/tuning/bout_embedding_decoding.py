"""Purged, nested linear decoding of task variables from cached full-dimensional embeddings."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from .bout_decoding_metrics import TrialMetric, summarize_predictions, plot_results


TARGETS = {
    'current_choice': ('Current choice', {'Left': 0, 'Right': 1}),
    'current_outcome': ('Current outcome', {'Omission': 0, 'Reward': 1}),
    'previous_choice': ('Previous choice', {'Left': 0, 'Right': 1}),
    'previous_outcome': ('Previous outcome', {'Omission': 0, 'Reward': 1}),
    'next_choice': ('Next choice', {'Left': 0, 'Right': 1}),
    'next_stay_switch': ('Next stay/switch', {'Stay': 0, 'Switch': 1}),
    'recent_left_fraction': ('Prior 5 choices · left fraction', None),
    'recent_reward_fraction': ('Prior 5 choices · reward fraction', None),
}
MODELS = ['embedding', 'spike_counts', 'bout_inputs', 'task_context', 'context_embedding']


def ridge_grid(x, y, weight, train, test, alphas, *, return_parameters=False):
    """Fit training-only imputation/scaling and weighted ridge with an unpenalized intercept."""
    values = x[train].astype(float)
    weights = weight[train]/weight[train].sum()
    known = np.isfinite(values)
    mean = np.divide(np.nansum(values*weights[:, None], axis=0), (known*weights[:, None]).sum(0),
                     out=np.zeros(x.shape[1]), where=(known*weights[:, None]).sum(0) > 0)
    values = np.where(known, values, mean)-mean
    scale = np.sqrt(np.sum(weights[:, None]*values**2, axis=0))
    scale[scale < 1e-10] = 1
    values /= scale
    target_mean = np.dot(weights, y[train])
    gram = values.T @ (values*weights[:, None])
    cross = values.T @ (weights*(y[train]-target_mean))
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    coefficients = eigenvectors @ ((eigenvectors.T @ cross)[:, None]/
                                   (np.maximum(eigenvalues, 0)[:, None]+np.asarray(alphas)[None]))
    validation = np.where(np.isfinite(x[test]), x[test], mean)
    prediction = ((validation-mean)/scale) @ coefficients + target_mean
    if return_parameters:
        raw_coefficients = coefficients/scale[:, None]
        return prediction, dict(direction=raw_coefficients, intercept=target_mean-mean @ raw_coefficients)
    return prediction


def far_from(ranks, held_out, gap):
    return np.abs(ranks[:, None]-ranks[held_out][None]).min(axis=1) > gap


def cross_validate(x, row_trials, target, ranks, folds, cfg):
    valid = np.isfinite(target)
    row_target = target[row_trials]
    counts = np.bincount(row_trials, minlength=len(target))
    weights = 1/counts[row_trials]
    predictions = np.full(len(row_trials), np.nan)
    details = []
    for fold in range(int(cfg.outer_folds)):
        held_out = folds == fold
        test = held_out & valid
        train = valid & ~held_out & far_from(ranks, held_out, int(cfg.purge_trials))
        if not test.any() or train.sum() < 30:
            raise ValueError('Too few training or held-out trials')
        errors = np.zeros(len(cfg.alphas))
        for inner_ids in np.array_split(np.flatnonzero(train), int(cfg.inner_folds)):
            validation = np.zeros(len(target), bool)
            validation[inner_ids] = True
            inner_train = train & far_from(ranks, validation, int(cfg.purge_trials))
            if inner_train.sum() < 20:
                raise ValueError('Too few inner training trials after purging')
            row_validation = validation[row_trials]
            predicted = ridge_grid(x, row_target, weights, inner_train[row_trials], row_validation, cfg.alphas)
            errors += np.sum(weights[row_validation, None]*(predicted-row_target[row_validation, None])**2, axis=0)
        best = float(cfg.alphas[int(np.argmin(errors))])
        row_test = test[row_trials]
        predictions[row_test] = ridge_grid(x, row_target, weights, train[row_trials], row_test, [best])[:, 0]
        if (train & held_out).any() or not far_from(ranks, held_out, int(cfg.purge_trials))[train].all():
            raise AssertionError('Training/evaluation overlap')
        details.append(dict(fold=fold+1, alpha=best, train_trials=int(train.sum()), test_trials=int(test.sum()),
                            purged_trials=int((valid & ~held_out & ~train).sum())))
    if not np.isfinite(predictions[valid[row_trials]]).all():
        raise ValueError('Incomplete held-out predictions')
    return predictions, details


def context_matrix(features, target):
    time = features.recording_minute.to_numpy()/60
    columns = [time, time**2, time**3,
               features.reward_probability_left.to_numpy(), features.reward_probability_right.to_numpy()]
    if target.startswith('previous_') or target.startswith('recent_'):
        fields = ['current_choice', 'current_outcome']
    else:
        fields = ['previous_choice', 'previous_outcome', 'recent_left_fraction', 'recent_reward_fraction']
        if target == 'current_outcome':
            fields += ['current_choice']
        elif target.startswith('next_'):
            fields += ['current_choice', 'current_outcome']
    for field in fields:
        value = features[field]
        if field.endswith('choice'):
            value = value.map({'Left': 0, 'Right': 1})
        elif field.endswith('outcome'):
            value = value.map({'Omission': 0, 'Reward': 1})
        columns.append(value.to_numpy(float))
    values = np.column_stack(columns)
    # Missingness is explicit; numeric imputation is fitted inside each training split.
    return np.column_stack([values, ~np.isfinite(values)]).astype(float)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source/'config.yaml')
    feature_config = OmegaConf.load(source/'task_colors/config.yaml')
    if saved.encoder_signature != feature_config.encoder_signature or saved.source_identity != feature_config.source_identity:
        raise ValueError('Task annotations and embeddings have different provenance')
    if int(feature_config.history_trials) != 5 or cfg.purge_trials < 10:
        raise ValueError('Expected five-trial history and at least a ten-choice-trial purge')
    all_features = pd.read_csv(source/'task_colors/trial_task_features.csv')
    if all_features.trial_index.duplicated().any() or not all_features.cue_time_s.is_monotonic_increasing:
        raise ValueError('Invalid canonical task sequence')
    with np.load(source/'cache/cue_embeddings.npz') as cached:
        trial_ids, unit_ids = cached['trial_index'], cached['unit_ids']
        ranks = pd.Index(all_features.trial_index).get_indexer(trial_ids)
        if (ranks < 0).any():
            raise ValueError('Missing task labels for embedding trials')
        features = all_features.iloc[ranks].reset_index(drop=True)
        total = cached['phase_counts'].sum(-1)
        trial_rows, unit_rows = np.where(total > 0)
        embeddings = cached['embedding'][trial_rows, unit_rows].astype(float)
        phases = cached['phase_counts'][trial_rows, unit_rows].astype(float)
        events = cached['bout_events'].reshape(len(trial_ids), -1).astype(float)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if embeddings.shape[1] != 128 or not np.isfinite(embeddings).all() or (norm <= 0).any():
        raise ValueError('Expected finite nonzero 128-dimensional embeddings')
    embeddings /= norm
    spike_features = np.column_stack([np.log1p(phases), phases[:, 1]/phases.sum(1)])
    fold_lookup = np.empty(len(all_features), int)
    for fold, block in enumerate(np.array_split(np.arange(len(all_features)), int(cfg.outer_folds))):
        fold_lookup[block] = fold
    folds = fold_lookup[ranks]
    # Verify that future choices occur after the entire current embedding window.
    future_time = all_features.cue_time_s.shift(-1).iloc[ranks].to_numpy()
    future_gap = future_time-features.cue_time_s.to_numpy()-float(saved.after_s)
    if np.any(future_gap[np.isfinite(future_gap)] <= 0):
        raise ValueError('Some future choices overlap the current embedding window')
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True),
        'encoder_signature': str(saved.encoder_signature), 'source_identity': str(saved.source_identity),
        'points': len(trial_rows), 'units': len(np.unique(unit_rows)), 'trials': len(trial_ids),
        'classification_metric': 'Trial-count-weighted mean of within-block AUC; single-class blocks excluded.',
        'regression_metric': 'R2 relative to held-out block means; global R2 also saved as pooled_score.',
        'minimum_next_cue_gap_after_embedding_s': float(np.nanmin(future_gap)),
        'encoder_pretrained_on_evaluation_recording': True}), output/'config.yaml')
    assignments = features[['trial_index', 'cue_time_s']].copy()
    assignments['canonical_choice_rank'] = ranks
    assignments['outer_fold'] = folds+1
    assignments.to_csv(output/'trial_folds.csv', index=False)
    rng = np.random.default_rng(int(cfg.seed))
    bootstrap_counts = []
    for _ in range(int(cfg.bootstrap_repeats)):
        starts = rng.integers(0, len(trial_ids), int(np.ceil(len(trial_ids)/cfg.bootstrap_block_trials)))
        selected = ((starts[:, None]+np.arange(int(cfg.bootstrap_block_trials))) % len(trial_ids)).ravel()[:len(trial_ids)]
        bootstrap_counts.append(np.bincount(selected, minlength=len(trial_ids)))
    bootstrap_counts = np.asarray(bootstrap_counts)
    summaries, selections, fold_metrics, trial_predictions, differences = [], [], [], [], []
    all_predictions = np.full((len(TARGETS), len(MODELS), len(trial_rows)), np.nan, np.float32)
    all_targets = np.full((len(TARGETS), len(trial_ids)), np.nan)
    print(f'Decoding {len(trial_rows):,} neuron–trial embeddings; {len(trial_ids)} trials; CPU only.', flush=True)
    for target_index, (target_name, (label, mapping)) in enumerate(TARGETS.items()):
        binary = mapping is not None
        target = (features[target_name].map(mapping) if binary else features[target_name]).to_numpy(float)
        all_targets[target_index] = target
        valid = np.isfinite(target)
        context = context_matrix(features, target_name)
        models = {'embedding': (embeddings, trial_rows), 'spike_counts': (spike_features, trial_rows),
                  'bout_inputs': (events, np.arange(len(trial_ids))),
                  'task_context': (context, np.arange(len(trial_ids))),
                  'context_embedding': (np.column_stack([context[trial_rows], embeddings]), trial_rows)}
        boots, scores = {}, {}
        for model_index, model in enumerate(MODELS):
            x, rows = models[model]
            predicted, details = cross_validate(x, rows, target, ranks, folds, cfg)
            for detail in details:
                selections.append(dict(target=target_name, model=model, **detail))
            point_prediction = predicted if len(rows) == len(trial_rows) else predicted[trial_rows]
            all_predictions[target_index, model_index] = point_prediction
            counts = np.bincount(trial_rows, minlength=len(trial_ids))
            consensus = np.bincount(trial_rows, weights=point_prediction, minlength=len(trial_ids))/counts
            for level, row_ids, values in [('neuron_trial', trial_rows, point_prediction),
                                          ('trial_consensus', np.arange(len(trial_ids)), consensus)]:
                use = valid[row_ids]
                result, bootstrap = summarize_predictions(target[row_ids[use]], values[use], row_ids[use],
                                                          binary, len(trial_ids), bootstrap_counts, folds)
                summaries.append(dict(target=target_name, label=label, model=model, level=level, **result))
                boots[(model, level)], scores[(model, level)] = bootstrap, result['score']
                for fold in range(int(cfg.outer_folds)):
                    subset = use & (folds[row_ids] == fold)
                    metric = TrialMetric(target[row_ids[subset]], values[subset], row_ids[subset], binary, len(trial_ids))
                    fold_metrics.append(dict(target=target_name, model=model, level=level, fold=fold+1,
                                             score=metric(np.ones(len(trial_ids)))))
            trial_predictions.extend(dict(target=target_name, model=model, trial_index=int(trial_ids[index]),
                fold=int(folds[index]+1), actual=float(target[index]), prediction=float(consensus[index]))
                for index in np.flatnonzero(valid))
            print(f'{label} · {model}: individual {scores[(model,"neuron_trial")]:.3f}; '
                  f'trial consensus {scores[(model,"trial_consensus")]:.3f}', flush=True)
        for level in ['neuron_trial', 'trial_consensus']:
            for model, baseline in [('embedding', 'spike_counts'), ('embedding', 'bout_inputs'),
                                    ('context_embedding', 'task_context')]:
                delta = boots[(model, level)]-boots[(baseline, level)]
                lower, upper = np.nanquantile(delta, [.025, .975])
                differences.append(dict(target=target_name, level=level, model=model, baseline=baseline,
                    difference=scores[(model, level)]-scores[(baseline, level)], ci_low=lower, ci_high=upper))
        # Persist completed targets so a long analysis can be reviewed as it progresses.
        pd.DataFrame(summaries).to_csv(output/'decoding_summary.csv', index=False)
        pd.DataFrame(selections).to_csv(output/'regularization_choices.csv', index=False)
        pd.DataFrame(fold_metrics).to_csv(output/'fold_metrics.csv', index=False)
        pd.DataFrame(trial_predictions).to_csv(output/'trial_predictions.csv', index=False)
        pd.DataFrame(differences).to_csv(output/'paired_comparisons.csv', index=False)
    np.savez_compressed(output/'cache/held_out_predictions.npz', prediction=all_predictions,
        target=all_targets, target_names=np.array(list(TARGETS)), models=np.array(MODELS),
        trial_ids=trial_ids, point_trial_rows=trial_rows, point_unit_ids=unit_ids[unit_rows], outer_fold=folds)
    (output/'methods.txt').write_text(
        'Frozen event-informed NuCLR epoch 10; all cached nonzero-spike cue windows, not the UMAP display subsample.\n'
        'One 128D L2-normalized embedding per neuron and trial. Each embedding includes population attention and bout-event inputs; it is not isolated single-neuron evidence.\n'
        'Shared linear ridge probe (0/1 least-squares for binary labels; regression for fractions). No neuron-specific decoder or population concatenation.\n'
        'Five contiguous canonical choice-trial blocks; all neurons from a trial share its fold. Ten choice-trial gaps around each held-out block.\n'
        'Nested three-block CV with the same purge chooses ridge strength by trial-weighted squared error. Imputation, scaling, intercept, and coefficients fitted on training rows only.\n'
        'Loss is mean squared error plus alpha times squared standardized coefficients; intercept unpenalized. Every trial has total weight one.\n'
        'Choice, reward, and future switch are coded 1 for right, reward, and switch. Histories use the previous five choice trials, excluding current; complete valid histories only.\n'
        'No-response trials excluded from choice sequence. Ambiguous records retain their original positions and invalidate affected labels.\n'
        'Spike baseline: log(1+pre-cue count), log(1+post-cue count), post-cue spike fraction. Bout baseline: all 350 supplied onset/offset input bins.\n'
        'Task context always includes recording time (linear/quadratic/cubic) and scheduled left/right reward probabilities.\n'
        'For current choice: previous choice/outcome and preceding five choice/reward fractions. For current outcome: add current choice.\n'
        'For future labels: add current choice and outcome. For past/history targets: current choice/outcome only, without history predictors that would reveal the target.\n'
        'Context + embedding uses the identical target-specific context. Missing context predictors have explicit indicators and training-only mean imputation.\n'
        'Primary individual score: within-block trial-weighted AUC or R2 of neuron-trial predictions. Consensus: mean predictions across active neurons before scoring.\n'
        'AUC is calculated within each held-out block, then weighted by eligible trial count. Blocks with one class cannot support AUC and are excluded from that metric, not from training/evaluation predictions.\n'
        'Within-block R2 is 1 minus total prediction SSE divided by total within-block target sum of squares; prediction errors from constant-target blocks remain included.\n'
        'Pooled cross-block AUC/global R2 are retained as pooled_score. First held-out block contains only left choices, making pooled choice AUC potentially misleading.\n'
        'Binary AUC uses raw linear scores; balanced accuracy uses threshold 0.5; Brier score clips predictions to [0,1].\n'
        '500 circular moving-block bootstrap resamples of held-out trials, 20 trials per block, all neurons together; 95% percentile intervals and paired model differences.\n'
        'Intervals condition on fitted decoders, are exploratory/unadjusted across targets, and are not permutation significance tests.\n'
        'Encoder trained on this recording before probing. Decoder-held-out interpolation, not end-to-end unseen-session generalization or a prospective online forecasting test.\n')
    plot_results(pd.DataFrame(summaries), output)
    print(output/'task_decoding.png', flush=True)
