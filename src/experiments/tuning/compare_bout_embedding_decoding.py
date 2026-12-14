"""Compare original and lick-informed checkpoints on identical held-out decoding trials."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.checkpoints import checkpoint_run_dir, checkpoint_signature, load_checkpoint
from .bout_embedding_decoding import TARGETS, MODELS, context_matrix, cross_validate
from .bout_decoding_metrics import summarize_predictions


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(17, 11), gridspec_kw={'height_ratios': [2.2, 1]})
    for row, metric in enumerate(['ROC AUC', 'Within-block R2']):
        for col, level in enumerate(['neuron_trial', 'trial_consensus']):
            ax = axes[row, col]
            part = summary.loc[summary.metric.eq(metric) & summary.level.eq(level)]
            names = part.target.unique()
            for model, offset, color, label in [('original', -.12, '#747474', 'Original · spike inputs'),
                                                ('informed', .12, '#0072b2', 'With lick onset/offset inputs')]:
                values = part.loc[part.model.eq(model)].set_index('target').loc[names]
                ax.errorbar(values.score, np.arange(len(names))+offset,
                    xerr=np.maximum(0, np.vstack([values.score-values.ci_low, values.ci_high-values.score])),
                    fmt='o', color=color, ms=6, capsize=3, label=label)
            ax.set_yticks(np.arange(len(names)), part.drop_duplicates('target').set_index('target').loc[names, 'label'])
            ax.invert_yaxis()
            ax.axvline(.5 if row == 0 else 0, ls='--', color='#555555', lw=1)
            ax.set_xlabel('Within-block ROC AUC (0.5 = chance)' if row == 0 else 'Within-block R² (0 = block means)')
            if row == 0:
                ax.set_xlim(.3, .95)
                ax.set_title('Individual neuron–trial embeddings' if col == 0 else 'Average decoder predictions per trial', fontsize=13)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='x', alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94), ncol=2, frameon=False, fontsize=12)
    fig.suptitle('December 10 · Original versus lick-informed NuCLR', fontsize=22, y=.985)
    fig.tight_layout(rect=(.01, .13, .99, .90), h_pad=2.2, w_pad=2.5)
    fig.text(.04, .035, 'Identical 104,221 active neuron–trial windows, 522 trials, 314 contributing neurons, labels, held-out blocks, and decoder protocol.\n'
        'Five contiguous blocks with 10-trial gaps; nested ridge selection. Bars: paired-trial-block-bootstrap 95% intervals.\n'
        'Existing checkpoints: original trained on 25 pre-opto recordings; lick-informed on 6 behavior recordings. Both 10 epochs, with different update counts.\n'
        'Comparison measures differences between these trained representations; it does not isolate the causal effect of adding lick inputs.',
        fontsize=10, linespacing=1.6)
    fig.savefig(output/'original_vs_lick_informed.png', dpi=180, facecolor='white')
    plt.close(fig)


def run(cfg):
    source, original, output = Path(cfg.source), Path(cfg.original_source), Path(cfg.output)
    decoder = OmegaConf.load(source/'task_decoding/config.yaml')
    new_config = OmegaConf.load(source/'config.yaml')
    old_config = OmegaConf.load(original/'cache/config.yaml')
    if old_config.source_identity != new_config.source_identity:
        raise ValueError('Recording identities differ')
    for field in ['before_s', 'after_s']:
        if old_config[field] != new_config[field]:
            raise ValueError('Embedding windows differ')
    with np.load(source/'task_decoding/cache/held_out_predictions.npz') as cached:
        informed_predictions = cached['prediction']
        targets = cached['target']
        trial_ids, trial_rows, point_units = cached['trial_ids'], cached['point_trial_rows'], cached['point_unit_ids']
        folds = cached['outer_fold']
        np.testing.assert_array_equal(cached['target_names'], list(TARGETS))
        np.testing.assert_array_equal(cached['models'], MODELS)
    with np.load(source/'cache/cue_embeddings.npz') as new, np.load(original/'cache/cue_embeddings.npz') as old:
        np.testing.assert_array_equal(old['unit_id'], new['unit_ids'])
        np.testing.assert_array_equal(new['trial_index'], trial_ids)
        old_trial_rows = pd.Index(old['stored_trial_index']).get_indexer(trial_ids)
        unit_rows = pd.Index(old['unit_id']).get_indexer(point_units)
        if (old_trial_rows < 0).any() or (unit_rows < 0).any():
            raise ValueError('Cannot align every evaluated point')
        np.testing.assert_array_equal(old['phase_counts'][old_trial_rows], new['phase_counts'])
        expected_trial_rows, expected_unit_rows = np.where(new['phase_counts'].sum(-1) > 0)
        np.testing.assert_array_equal(trial_rows, expected_trial_rows)
        np.testing.assert_array_equal(unit_rows, expected_unit_rows)
        embeddings = old['embedding'][old_trial_rows[trial_rows], unit_rows].astype(float)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if embeddings.shape[1] != 128 or not np.isfinite(embeddings).all() or (norm <= 0).any():
        raise ValueError('Invalid original model embeddings')
    embeddings /= norm
    all_features = pd.read_csv(source/'task_colors/trial_task_features.csv')
    ranks = pd.Index(all_features.trial_index).get_indexer(trial_ids)
    features = all_features.iloc[ranks].reset_index(drop=True)
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    audit = []
    for model, checkpoint, signature in [
        ('original', old_config.checkpoint_identity.encoder_checkpoint, old_config.checkpoint_identity.encoder_signature),
        ('informed', new_config.encoder_checkpoint, new_config.encoder_signature)]:
        if checkpoint_signature(checkpoint) != signature:
            raise ValueError('Checkpoint differs from embedding cache')
        saved = load_checkpoint(checkpoint)
        training = saved['config']
        manifest = pd.read_csv(checkpoint_run_dir(checkpoint)/'data_manifest.csv')
        audit.append(dict(model=model, checkpoint=str(checkpoint), encoder_signature=str(signature),
            epoch=int(saved['epoch']), ready_recordings=int(manifest.status.eq('ready').sum()),
            sampling_domain=training['data']['domain'], seed=training['seed'],
            bout_inputs=bool(training['model'].get('use_bout_events', False)),
            train_steps=sum(row['train_steps'] for row in saved['history']),
            train_pairs=sum(row['train_pairs'] for row in saved['history']),
            embedding_dim=training['model']['dim'], bin_size_s=training['sampling']['bin_size'],
            window_s=training['sampling']['duration']))
    pd.DataFrame(audit).to_csv(output/'training_comparison.csv', index=False)
    OmegaConf.save(OmegaConf.create({**OmegaConf.to_container(cfg, resolve=True),
        'decoding_protocol': OmegaConf.to_container(decoder, resolve=True),
        'matched_phase_counts': True, 'matched_full_encoder_unit_order': True,
        'original_checkpoint_signature': audit[0]['encoder_signature'],
        'informed_checkpoint_signature': audit[1]['encoder_signature']}), output/'config.yaml')
    n = len(trial_ids)
    counts = np.bincount(trial_rows, minlength=n)
    rng = np.random.default_rng(int(decoder.seed))
    boot_counts = []
    for _ in range(int(decoder.bootstrap_repeats)):
        starts = rng.integers(0, n, int(np.ceil(n/decoder.bootstrap_block_trials)))
        selected = ((starts[:, None]+np.arange(int(decoder.bootstrap_block_trials))) % n).ravel()[:n]
        boot_counts.append(np.bincount(selected, minlength=n))
    summary, differences, selections, trial_predictions = [], [], [], []
    old_predictions = np.full((len(TARGETS), 2, len(trial_rows)), np.nan, np.float32)
    for k, (target_name, (label, mapping)) in enumerate(TARGETS.items()):
        target = targets[k]
        expected = (features[target_name].map(mapping) if mapping else features[target_name]).to_numpy(float)
        np.testing.assert_allclose(target, expected, equal_nan=True)
        binary, valid = mapping is not None, np.isfinite(target)
        context = context_matrix(features, target_name)
        results, samples = {}, {}
        for variant, x in enumerate([embeddings, np.column_stack([context[trial_rows], embeddings])]):
            predicted, detail = cross_validate(x, trial_rows, target, ranks, folds, decoder)
            old_predictions[k, variant] = predicted
            for row in detail:
                selections.append(dict(target=target_name, model='original' if variant == 0 else 'context_original', **row))
        models = {'original': old_predictions[k, 0],
                  'informed': informed_predictions[k, MODELS.index('embedding')],
                  'context_original': old_predictions[k, 1],
                  'context_informed': informed_predictions[k, MODELS.index('context_embedding')]}
        for model, point in models.items():
            consensus = np.bincount(trial_rows, weights=point, minlength=n)/counts
            for level, rows, values in [('neuron_trial', trial_rows, point), ('trial_consensus', np.arange(n), consensus)]:
                use = valid[rows]
                result, bootstrap = summarize_predictions(target[rows[use]], values[use], rows[use], binary, n, boot_counts, folds)
                summary.append(dict(target=target_name, label=label, model=model, level=level, **result))
                results[model, level], samples[model, level] = result['score'], bootstrap
            trial_predictions.extend(dict(target=target_name, model=model, trial_index=int(trial_ids[i]),
                fold=int(folds[i]+1), actual=float(target[i]), prediction=float(consensus[i])) for i in np.flatnonzero(valid))
        for level in ['neuron_trial', 'trial_consensus']:
            for model, baseline in [('informed', 'original'), ('context_informed', 'context_original')]:
                lower, upper = np.nanquantile(samples[model, level]-samples[baseline, level], [.025, .975])
                differences.append(dict(target=target_name, label=label, level=level, model=model, baseline=baseline,
                    difference=results[model, level]-results[baseline, level], ci_low=lower, ci_high=upper))
        print(f'{label}: individual original {results["original","neuron_trial"]:.3f} → informed '
              f'{results["informed","neuron_trial"]:.3f}; consensus {results["original","trial_consensus"]:.3f} → '
              f'{results["informed","trial_consensus"]:.3f}', flush=True)
        pd.DataFrame(summary).to_csv(output/'comparison_summary.csv', index=False)
        pd.DataFrame(differences).to_csv(output/'paired_differences.csv', index=False)
    pd.DataFrame(selections).to_csv(output/'original_regularization_choices.csv', index=False)
    pd.DataFrame(trial_predictions).to_csv(output/'trial_predictions.csv', index=False)
    np.savez_compressed(output/'cache/original_held_out_predictions.npz', prediction=old_predictions,
        targets=targets, target_names=np.array(list(TARGETS)), models=np.array(['original', 'context_original']),
        trial_ids=trial_ids, point_trial_rows=trial_rows, point_unit_ids=point_units, outer_fold=folds)
    (output/'methods.txt').write_text(
        'Original spike-only epoch-10 NuCLR versus lick-informed epoch-10 NuCLR. Cached embeddings; no encoder retraining.\n'
        'Identical 522 trials, full encoder population order (318 units), exact pre/post cue spike counts, and 104221 nonzero-spike neuron-trial windows (314 contributing units).\n'
        'Original cache has 523 trials; its one additional trial is excluded to match the lick-informed evaluation.\n'
        'All 128 dimensions, L2 normalization, same linear ridge probes, nested regularization grid, trial weights, five contiguous outer blocks, three inner blocks, and ten-choice-trial purges.\n'
        'Existing informed held-out predictions reused; original predictions fitted with exactly the saved protocol.\n'
        'Within-block AUC (trial-count weighted, single-class blocks excluded); R2 relative to blockwise means. Global metrics retained in pooled_score.\n'
        'Paired moving-block bootstrap: 500 draws of 20-trial blocks, all neurons together, same resamples for every model. Intervals conditional on fitted decoders; exploratory and unadjusted across targets.\n'
        'Report embedding-only comparison and target-specific task-context-plus-embedding comparison. Consensus averages decoder predictions, not embeddings.\n'
        'Original trained on 25 pre-opto recordings with 17420 updates; informed trained on 6 behavior recordings with 3760 updates. Both seed 0 and ten epochs.\n'
        'Training cohorts, sampling domains, and update exposure differ: this compares existing checkpoints, not a controlled causal ablation of lick annotations.\n'
        'Both encoders have seen December 10 in training. Per-neuron embeddings include population context. Reward-coupled lick timing is an intended input feature in the informed model.\n')
    plot(pd.DataFrame(summary), output)
    print(output/'original_vs_lick_informed.png', flush=True)
