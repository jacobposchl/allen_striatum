"""Fit an outcome direction on December 10 and transfer it unchanged to other sessions."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import torch

from src.common.checkpoints import checkpoint_identity, checkpoint_run_dir, load_model
from src.data.recording import Recording
from .bout_input_embedding_views import extract_trial_cache
from .bout_embedding_decoding import ridge_grid, far_from
from .bout_decoding_metrics import summarize_predictions, TrialMetric
from .bout_embedding_task_colors import OUTCOME_COLORS


def load_cache(path):
    trials, units = pd.read_csv(path/'trials.csv'), pd.read_csv(path/'units.csv')
    with np.load(path/'cache/cue_embeddings.npz') as cache:
        np.testing.assert_array_equal(cache['trial_index'], trials.stored_trial_index)
        np.testing.assert_array_equal(cache['unit_ids'], units.id)
        trial_rows, unit_rows = np.where(cache['phase_counts'].sum(-1) > 0)
        vectors = cache['embedding'][trial_rows, unit_rows].astype(float)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if vectors.shape[1] != 128 or not np.isfinite(vectors).all() or (norm <= 0).any():
        raise ValueError('Expected finite, nonzero 128D embeddings')
    vectors /= norm
    if not trials.rewarded.isin([0, 1]).all():
        raise ValueError('Unknown outcomes in eligible trial cache')
    return trials, units, trial_rows, unit_rows, vectors


def fit_source(source, output):
    """Choose regularization using December 10 alone, then fit on all December 10 trials."""
    protocol = OmegaConf.load(source/'task_decoding/config.yaml')
    trials, units, rows, unit_rows, vectors = load_cache(source)
    folds = pd.read_csv(source/'task_decoding/trial_folds.csv')
    np.testing.assert_array_equal(folds.trial_index, trials.stored_trial_index)
    target = trials.rewarded.to_numpy(float)
    counts = np.bincount(rows, minlength=len(trials))
    weights = 1/counts[rows]
    errors = np.zeros(len(protocol.alphas))
    selections = []
    for fold in range(1, int(protocol.outer_folds)+1):
        test = folds.outer_fold.eq(fold).to_numpy()
        train = ~test & far_from(folds.canonical_choice_rank.to_numpy(), test, int(protocol.purge_trials))
        predicted = ridge_grid(vectors, target[rows], weights, train[rows], test[rows], protocol.alphas)
        losses = np.sum(weights[test[rows], None]*(predicted-target[rows[test[rows]], None])**2, axis=0)
        errors += losses
        selections.extend(dict(fold=fold, alpha=float(alpha), validation_mse=loss/test.sum(),
                               validation_trials=int(test.sum())) for alpha, loss in zip(protocol.alphas, losses))
    alpha = float(protocol.alphas[int(np.argmin(errors))])
    all_rows = np.ones(len(rows), bool)
    _, parameters = ridge_grid(vectors, target[rows], weights, all_rows, all_rows, [alpha], return_parameters=True)
    direction, intercept = parameters['direction'][:, 0], float(parameters['intercept'][0])
    pd.DataFrame(selections).to_csv(output/'dec10_regularization_validation.csv', index=False)
    pd.DataFrame(dict(alpha=list(protocol.alphas), validation_mse=errors/len(trials))).to_csv(
        output/'dec10_regularization_selection.csv', index=False)
    pd.DataFrame(dict(dimension=np.arange(1, 129), weight=direction)).to_csv(output/'dec10_outcome_direction.csv', index=False)
    np.savez_compressed(output/'cache/frozen_decoder.npz', direction=direction, intercept=intercept,
                        alpha=alpha, threshold=.5)
    print(f'Frozen December 10 decoder: alpha={alpha:g}, {len(trials)} trials, {len(rows):,} active windows.', flush=True)
    return direction, intercept, alpha, protocol


def plot(summary, sessions, reference, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    ax = axes[0, 0]
    names = ['December 10 · CV reference'] + [session['label'] for session in sessions]
    values = [reference] + [summary.loc[summary.session.eq(session['name'])].set_index('level') for session in sessions]
    for level, shift, color, label in [('neuron_trial', -.10, '#396aaf', 'Individual embeddings'),
                                      ('trial_consensus', .10, '#8e44ad', 'Mean prediction per trial')]:
        data = pd.DataFrame([value.loc[level] for value in values])
        ax.errorbar(data.score, np.arange(len(names))+shift,
                    xerr=np.maximum(0, np.vstack([data.score-data.ci_low, data.ci_high-data.score])),
                    fmt='o', ms=6, capsize=3, color=color, label=label)
    ax.set_yticks(np.arange(len(names)), names)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.02), xlabel='ROC AUC (0.5 = chance)', title='Frozen decoder transfer')
    ax.axvline(.5, ls='--', color='#777777', lw=1)
    ax.legend(frameon=False, fontsize=10, loc='lower left')
    ax.spines[['top', 'right']].set_visible(False)
    all_scores = np.concatenate([session['scores'] for session in sessions])
    bins = np.linspace(min(0, all_scores.min()), max(1, all_scores.max()), 31)
    for ax, session in zip([axes[0, 1], axes[1, 0], axes[1, 1]], sessions):
        for outcome, label in [(0, 'Omission'), (1, 'Reward')]:
            values = session['scores'][session['outcome'] == outcome]
            ax.hist(values, bins=bins, density=True, histtype='stepfilled', alpha=.22, color=OUTCOME_COLORS[label])
            ax.hist(values, bins=bins, density=True, histtype='step', lw=2, color=OUTCOME_COLORS[label], label=label)
        row = summary.loc[summary.session.eq(session['name']) & summary.level.eq('trial_consensus')].iloc[0]
        ax.set(title=f'{session["label"]} · {len(session["scores"])} trials\nAUC {row.score:.3f} · balanced accuracy {row.balanced_accuracy:.1%}',
               xlabel='Frozen December 10 outcome score', ylabel='Density within outcome')
        ax.axvline(.5, color='#555555', ls='--', lw=1, label='Fixed decision threshold')
        ax.legend(frameon=False, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Outcome decoding across sessions · Fit on December 10 only', fontsize=21, y=.985)
    fig.tight_layout(rect=(.01, .13, .99, .95), h_pad=3, w_pad=3)
    fig.text(.04, .035, 'One frozen 128D direction, intercept, and threshold for every target session. No target-label fitting, calibration, centering, or sign reversal.\n'
        'Target AUC uses the full session; December 10 reference uses the earlier within-block cross-validation. Intervals: 95% trial-block bootstrap.\n'
        'Each target trial contributes once to the histograms. All sessions were seen by the NuCLR encoder, but target sessions were unseen by this decoder.',
        fontsize=10.5, linespacing=1.6)
    fig.savefig(output/'cross_session_outcome_transfer.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    source_config = OmegaConf.load(source/'config.yaml')
    for field in ['before_s', 'after_s', 'regions']:
        if cfg[field] != source_config[field]:
            raise ValueError(f'Target extraction differs from source: {field}')
    identity = checkpoint_identity(source_config.encoder_checkpoint)
    if identity['encoder_signature'] != source_config.encoder_signature:
        raise ValueError('Encoder checkpoint differs from December 10 embeddings')
    direction, intercept, alpha, protocol = fit_source(source, output)
    # Freeze the decoder before reading outcomes from any target session.
    manifest = pd.read_csv(checkpoint_run_dir(source_config.encoder_checkpoint)/'data_manifest.csv')
    model, training, saved = None, None, None
    summaries, by_choice, session_data, provenance = [], [], [], []
    torch.set_num_threads(int(cfg.cpu_threads))
    for session in cfg.sessions:
        cache_path = Path(cfg.embedding_root)/session.name
        if not (cache_path/'cache/cue_embeddings.npz').exists():
            if model is None:
                model, training, saved = load_model(source_config.encoder_checkpoint, device=cfg.device)
            cache_path.mkdir(parents=True, exist_ok=True)
            _, _, units, trials, source_identity = extract_trial_cache(cfg, session, model, training, cache_path)
            OmegaConf.save(OmegaConf.create({
                'checkpoint': str(source_config.encoder_checkpoint), **identity,
                'recording': str(session.recording), 'source_identity': source_identity,
                'before_s': float(cfg.before_s), 'after_s': float(cfg.after_s), 'regions': list(cfg.regions),
                'eligible_trials': len(trials), 'population_units': len(units), 'training_epoch': int(saved['epoch'])}),
                cache_path/'config.yaml')
        cache_config = OmegaConf.load(cache_path/'config.yaml')
        if cache_config.encoder_signature != identity['encoder_signature']:
            raise ValueError('Target cache comes from a different NuCLR checkpoint')
        for field in ['before_s', 'after_s', 'regions']:
            if cache_config[field] != cfg[field]:
                raise ValueError(f'Target cache window or population mismatch: {field}')
        with Recording(session.recording) as recording:
            if recording.identity != cache_config.source_identity:
                raise ValueError('Target cache recording identity mismatch')
        trials, units, rows, unit_rows, vectors = load_cache(cache_path)
        outcome = trials.rewarded.to_numpy(float)
        if np.unique(outcome).size != 2:
            raise ValueError('Target session needs both rewarded and omission trials')
        scores = vectors @ direction+intercept
        counts = np.bincount(rows, minlength=len(trials))
        supported = counts > 0
        consensus = np.divide(np.bincount(rows, weights=scores, minlength=len(trials)), counts,
                              out=np.full(len(trials), np.nan), where=supported)
        boot_counts = []
        rng = np.random.default_rng(int(cfg.seed))
        for _ in range(int(protocol.bootstrap_repeats)):
            starts = rng.integers(0, len(trials), int(np.ceil(len(trials)/protocol.bootstrap_block_trials)))
            sample = ((starts[:, None]+np.arange(int(protocol.bootstrap_block_trials))) % len(trials)).ravel()[:len(trials)]
            boot_counts.append(np.bincount(sample, minlength=len(trials)))
        temporal_blocks = np.empty(len(trials), int)
        for fold, block in enumerate(np.array_split(np.arange(len(trials)), int(protocol.outer_folds))):
            temporal_blocks[block] = fold
        for level, row_ids, prediction in [('neuron_trial', rows, scores),
                                           ('trial_consensus', np.flatnonzero(supported), consensus[supported])]:
            result, _ = summarize_predictions(outcome[row_ids], prediction, row_ids, True, len(trials), boot_counts,
                                              np.zeros(len(trials), int))
            block_metric = TrialMetric(outcome[row_ids], prediction, row_ids, True, len(trials), temporal_blocks)
            row = dict(session=session.name, label=session.label, level=level,
                neurons=int(len(np.unique(unit_rows))), population_units=len(units),
                reward_trials=int(np.sum(outcome[supported] == 1)), omission_trials=int(np.sum(outcome[supported] == 0)),
                predicted_reward_fraction=float(np.mean(consensus[supported] >= .5)),
                within_block_auc=block_metric(np.ones(len(trials))), **result)
            summaries.append(row)
        for choice, label in [(0, 'Left'), (1, 'Right')]:
            take = supported & trials.animal_response.eq(choice).to_numpy()
            if np.unique(outcome[take]).size == 2:
                by_choice.append(dict(session=session.name, choice=label, trials=int(take.sum()),
                    auc=roc_auc_score(outcome[take], consensus[take]),
                    balanced_accuracy=balanced_accuracy_score(outcome[take], consensus[take] >= .5)))
        frame = trials[['stored_trial_index', 'goCue_start_time', 'animal_response', 'rewarded']].copy()
        frame['outcome_score'] = consensus
        frame['predicted_reward'] = np.where(supported, (consensus >= .5).astype(float), np.nan)
        frame['contributing_neurons'] = counts
        frame.to_csv(output/f'{session.name}_trial_predictions.csv', index=False)
        np.savez_compressed(output/f'cache/{session.name}_predictions.npz', score=scores,
            trial_rows=rows, unit_ids=units.id.to_numpy()[unit_rows], trial_ids=trials.stored_trial_index.to_numpy(),
            rewarded=outcome, trial_score=consensus)
        encoder_trained = manifest.loc[manifest.id.eq(str(session.recording).replace('/', '_')), 'status'].eq('ready').any()
        provenance.append(dict(session=session.name, recording=session.recording, source_identity=cache_config.source_identity,
                               encoder_training_session=bool(encoder_trained), embedding_source=str(cache_path)))
        session_data.append(dict(name=session.name, label=session.label, scores=consensus[supported], outcome=outcome[supported]))
        last = summaries[-1]
        print(f'{session.label}: {len(trials)} trials, {last["neurons"]} active units; trial AUC {last["score"]:.3f} '
              f'[{last["ci_low"]:.3f}, {last["ci_high"]:.3f}], balanced accuracy {last["balanced_accuracy"]:.3f}.', flush=True)
        pd.DataFrame(summaries).to_csv(output/'transfer_summary.csv', index=False)
    pd.DataFrame(by_choice).to_csv(output/'transfer_by_choice.csv', index=False)
    pd.DataFrame(provenance).to_csv(output/'session_provenance.csv', index=False)
    OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True), **identity,
        'chosen_alpha': alpha, 'intercept': intercept, 'threshold': .5,
        'decoder_training_session': 'December 10 only',
        'target_preprocessing': 'Per-vector L2 normalization only; source-fitted scaling absorbed into frozen weights.',
        'target_outcomes_used_for_fitting_or_selection': False}), output/'config.yaml')
    reference = pd.read_csv(source/'task_decoding/decoding_summary.csv')
    reference = reference.loc[reference.target.eq('current_outcome') & reference.model.eq('embedding')].set_index('level')
    plot(pd.DataFrame(summaries), session_data, reference, output)
    (output/'methods.txt').write_text(
        'Outcome transfer from December 10 to April 2, April 9, and March 31 using the same frozen lick-informed NuCLR epoch-10 checkpoint.\n'
        '128D cue-aligned embeddings, -0.5 to +3 s; CP/ACB SUA/MUA population; active neuron-trial windows only. All neuron slots supplied to encoder before active-window selection.\n'
        'Choose ridge alpha by five-block, ten-choice-trial-purged cross-validation on December 10 only, then fit one decoder on all eligible December 10 trials.\n'
        'Per-vector L2 normalization; December 10 feature means/scales absorbed into frozen raw-coordinate weights and intercept. No target centering or calibration.\n'
        'Transfer the same signed direction, intercept, and fixed 0.5 decision threshold. No target-label fitting, hyperparameter selection, threshold adjustment, or sign reversal.\n'
        'Primary AUC uses all target trials, with each trial equally weighted for per-neuron scoring. Trial consensus is the mean score over active neuron embeddings.\n'
        'Also report fixed-threshold balanced accuracy and five-contiguous-block AUC sensitivity, plus trial-consensus AUC separately for left/right choices.\n'
        '95% confidence intervals from 500 circular moving-block bootstrap samples of 20 trials; all neurons resampled together. Conditional on fitted source decoder.\n'
        'December 10 plot reference is earlier nested out-of-fold within-block AUC; it is not an in-sample score of the final transfer decoder.\n'
        'Target sessions were not used to fit this outcome decoder, but were included in NuCLR pretraining. Decoder transfer, not end-to-end unseen-session encoder generalization.\n')
    print(output/'cross_session_outcome_transfer.png', flush=True)
