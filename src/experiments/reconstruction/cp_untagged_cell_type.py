"""Apply a tagged-CP linear outcome-contrast probe without altering recorded labels."""
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.cp_outcome_response_shapes import plot_outcome_groups
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import CONDITIONS


def run(source, bootstrap_samples=2000):
    source = Path(source)
    if bootstrap_samples < 100:
        raise ValueError('Use at least 100 neuron-bootstrap samples.')
    output = source / 'cp_untagged_cell_type'
    output.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(source / 'cp_contrast_decoding/config.yaml')
    inference_cfg = OmegaConf.load(source / 'cell_type_decoding/config.yaml')
    torch.set_num_threads(4)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    tagged = units.ccf_acronym.eq('CP') & units.label.isin(['D1', 'D2'])
    untagged = units.ccf_acronym.eq('CP') & units.label.eq('Unlabeled')
    if not tagged.any() or not untagged.any():
        raise ValueError('Need tagged and explicitly unlabeled CP neurons.')
    print(f'Extracting joint representations: {tagged.sum()} tagged / {untagged.sum()} untagged CP neurons.', flush=True)
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, _ = decoder_features(checkpoint, identity, states, inference_cfg)
    masks = [trials.condition.eq(condition).to_numpy() for condition in CONDITIONS]
    if not all(mask.any() for mask in masks):
        raise ValueError('Need all four trial conditions.')
    means = [joint[mask].mean(0) for mask in masks]
    contrast = .5 * (means[0] + means[1] - means[2] - means[3])
    reference = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    indices = units.set_index('id').index.get_indexer(reference.id)
    if (indices < 0).any():
        raise ValueError('Probe reference contains missing neuron IDs.')
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        width = contrast.shape[-1]
        reference_contrast = saved['joint_contrasts'][:, width:2 * width].copy()
        reference_curves = saved['observed_curves'].reshape(len(reference), 4, -1).copy()
    np.testing.assert_allclose(contrast[indices], reference_contrast, rtol=1e-4, atol=1e-5)
    reference_cp = reference.ccf_acronym.eq('CP').to_numpy()
    np.testing.assert_array_equal(reference.loc[reference_cp, 'id'], units.loc[tagged, 'id'])
    training = reference_contrast[reference_cp].astype(float)
    truth = reference.loc[reference_cp, 'label'].eq('D2').to_numpy(dtype=int)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(
        solver='liblinear', class_weight='balanced', max_iter=2000, random_state=int(cfg.seed)))
    # Same inner-CV rule as the nested probe; outer holdouts were for performance evaluation.
    search = GridSearchCV(pipeline, {'logisticregression__C': list(cfg.regularization)},
                          scoring='roc_auc', cv=StratifiedKFold(int(cfg.inner_folds), shuffle=True,
                                                               random_state=int(cfg.seed)),
                          refit=True, n_jobs=1, error_score='raise')
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        search.fit(training, truth)
    model = search.best_estimator_
    probability = model.predict_proba(contrast[untagged].astype(float))[:, 1]
    prediction = np.where(probability >= .5, 'Predicted D2', 'Predicted D1')
    result = units.loc[untagged, ['id', 'ccf_acronym', 'label', 'firing_rate']].reset_index(drop=True)
    result['predicted_cell_type'] = prediction
    result['model_probability_d2'] = probability
    result['decision_margin_from_half'] = np.abs(probability - .5)
    result.to_csv(output / 'untagged_cp_predictions.csv', index=False)
    pd.DataFrame({'C': [p['logisticregression__C'] for p in search.cv_results_['params']],
                  'mean_inner_cv_auc': search.cv_results_['mean_test_score'],
                  'selected': [p == search.best_params_ for p in search.cv_results_['params']]}).to_csv(
                      output / 'probe_regularization_selection.csv', index=False)
    joblib.dump({'pipeline': model, 'training_unit_ids': reference.loc[reference_cp, 'id'].tolist(),
                 'feature': '0.5 * (LR + RR - LO - RO), joint decoder representation',
                 'threshold_d2': .5, 'checkpoint_epoch': int(checkpoint['epoch'])}, output / 'linear_probe.joblib')

    data_cfg = checkpoint['config']['data']
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as data:
        counts = data['counts'].astype(float)
        baseline, scale = data['baseline_hz'], data['scale_hz']
    factor = round(data_cfg['response_bin_s'] / data_cfg['bin_size_s'])
    rates = counts.reshape(len(trials), len(units), -1, factor).sum(-1) / data_cfg['response_bin_s']
    observed = (rates - baseline[..., None]) / scale[None, :, None]
    condition_curves = np.stack([observed[mask].mean(0) for mask in masks], axis=1)
    np.testing.assert_allclose(condition_curves[indices], reference_curves, rtol=1e-5, atol=1e-6)
    curves = condition_curves[untagged]
    outcomes = np.stack([.5 * (curves[:, 0] + curves[:, 1]),
                         .5 * (curves[:, 2] + curves[:, 3])], axis=1)
    time = data_cfg['response_start_s'] + data_cfg['response_bin_s'] * (np.arange(curves.shape[-1]) + .5)
    plot_outcome_groups(outcomes, prediction, time, output,
                        'predicted_cp_d1_d2_outcome_response_shapes',
                        'December 10 · Untagged CP neurons · Observed responses',
                        int(cfg.seed), bootstrap_samples)
    print(f'Final probe regularization C={search.best_params_["logisticregression__C"]}', flush=True)
    print(result.predicted_cell_type.value_counts().to_string(), flush=True)
    print(f'{np.sum(np.abs(probability - .5) < .1)}/{len(probability)} neurons have model P(D2) between 0.4 and 0.6.', flush=True)
