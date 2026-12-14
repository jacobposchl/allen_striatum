"""Project learned identities, trial states, and decoder-combined representations."""
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from umap import UMAP

from src.models.learned_neuron_trial_reconstruction import LearnedNeuronTrialReconstruction
from src.experiments.reconstruction.pooled_data import CONDITIONS
from src.experiments.reconstruction.latent_map_plots import plot_maps


def assemble_latents(source, checkpoint, trials, units):
    key, epoch = checkpoint['recording'], checkpoint['epoch']
    if checkpoint['unit_ids'] != units.id.astype(int).tolist():
        raise ValueError('Checkpoint neuron order differs from metadata')
    if checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint trial split differs from metadata')
    states = np.full((len(trials), checkpoint['config']['model']['state_dim']), np.nan, dtype=np.float32)
    identity = None
    for folder, split in [('training', 'train'), ('validation', 'validation')]:
        rows = np.flatnonzero(trials.split.eq(split))
        with np.load(source / folder / f'epochs/epoch_{epoch:02d}/{key}_embeddings.npz') as data:
            if data['trial_latents'].shape != states[rows].shape:
                raise ValueError('Saved trial embeddings do not match split rows')
            states[rows] = data['trial_latents']
            if identity is None:
                identity = data['static_embeddings'].copy()
            else:
                np.testing.assert_array_equal(identity, data['static_embeddings'])
    if not np.isfinite(states).all():
        raise ValueError('These maps require embeddings for every selected trial')
    return identity, states


@torch.inference_mode()
def decoder_features(checkpoint, identities, states, cfg):
    train_cfg = OmegaConf.create(checkpoint['config'])
    model = LearnedNeuronTrialReconstruction(len(identities), train_cfg.backbone,
        **OmegaConf.to_container(train_cfg.model)).to(cfg.device).eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    codes = torch.from_numpy(identities).to(cfg.device)
    np.testing.assert_allclose(model.static_codes(torch.arange(len(codes), device=cfg.device)).cpu().numpy(),
                               identities, atol=2e-6, rtol=2e-6)
    joint = np.empty((len(states), len(codes), train_cfg.model.hidden_dim), dtype=np.float32)
    response = np.empty((len(states), len(codes), model.response_bins), dtype=np.float32)
    for start in range(0, len(states), train_cfg.evaluation_batch_size):
        stop = min(len(states), start + train_cfg.evaluation_batch_size)
        trial = torch.from_numpy(states[start:stop]).to(cfg.device)
        combined = torch.cat((codes[None].expand(len(trial), -1, -1),
                              trial[:, None].expand(-1, len(codes), -1)), dim=-1)
        with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16, enabled=cfg.device == 'cuda'):
            hidden = model.decoder[:-1](combined)
            prediction = model.decoder[-1](hidden)
        joint[start:stop] = hidden.float().cpu().numpy()
        response[start:stop] = prediction.float().cpu().numpy()
    return joint, response


def metadata(trials, units, counts, baseline, train_cfg):
    train = trials.split.eq('train').to_numpy()
    duration = train_cfg.data.response_stop_s - train_cfg.data.response_start_s
    rates = counts.sum(-1) / duration
    means = {condition: rates[train & trials.condition.eq(condition).to_numpy()].mean(0) for condition in CONDITIONS}
    lr, rr, lo, ro = [means[condition] for condition in CONDITIONS]
    static = pd.DataFrame(dict(unit_id=units.id.to_numpy(), cell_type=units.label.to_numpy(),
        region=units.ccf_acronym.to_numpy(), firing_rate_hz=rates[train].mean(0),
        choice_contrast_hz=.5 * (lr + lo - rr - ro), outcome_contrast_hz=.5 * (lr + rr - lo - ro),
        choice_outcome_contrast_hz=(lr - lo) - (rr - ro)))
    trial = trials[['stored_trial_index', 'condition', 'split', 'bout_duration_s']].copy()
    trial['recording_minute'] = trials.onset_s / 60
    trial['choice'] = np.where(trials.condition.str.startswith('left'), 'Left', 'Right')
    trial['outcome'] = np.where(trials.condition.str.endswith('reward'), 'Reward', 'Omission')
    trial['firing_rate_hz'], trial['baseline_rate_hz'] = rates.mean(1), baseline.mean(1)
    pairs = pd.DataFrame(dict(unit_id=np.tile(units.id.to_numpy(), len(trials)),
        cell_type=np.tile(units.label.to_numpy(), len(trials)),
        region=np.tile(units.ccf_acronym.to_numpy(), len(trials)), firing_rate_hz=rates.ravel()))
    for column in ['stored_trial_index', 'condition', 'split', 'choice', 'outcome', 'recording_minute']:
        pairs[column] = np.repeat(trial[column].to_numpy(), len(units))
    if pairs.duplicated(['unit_id', 'stored_trial_index']).any():
        raise ValueError('Duplicate neuron–trial points')
    return static, trial, pairs


def project(values, train_rows, fit_rows, cfg, reduce_for_umap=False):
    if not np.isfinite(values).all():
        raise ValueError('Projection inputs contain nonfinite values')
    dimensions = min(cfg.joint_pca_dimensions, values.shape[1], len(train_rows)) if reduce_for_umap else 2
    pca = PCA(n_components=dimensions, svd_solver='randomized', random_state=cfg.seed)
    pca.fit(values[train_rows])
    scores = pca.transform(values)
    umap_input = scores if reduce_for_umap else values
    reducer = UMAP(n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist,
                   n_epochs=cfg.umap.epochs, metric='euclidean', random_state=cfg.seed,
                   transform_seed=cfg.seed, n_jobs=1)
    print(f'  UMAP fit: {len(fit_rows):,} points × {umap_input.shape[1]} features', flush=True)
    coordinates = np.empty((len(values), 2), dtype=np.float32)
    coordinates[fit_rows] = reducer.fit_transform(umap_input[fit_rows])
    remaining = np.flatnonzero(~np.isin(np.arange(len(values)), fit_rows))
    for start in range(0, len(remaining), cfg.umap.transform_batch_size):
        rows = remaining[start:start + cfg.umap.transform_batch_size]
        coordinates[rows] = reducer.transform(umap_input[rows])
        print(f'  UMAP projected {min(start + len(rows), len(remaining)):,}/{len(remaining):,} remaining points', flush=True)
    if not np.isfinite(coordinates).all():
        raise ValueError('UMAP produced nonfinite coordinates')
    return scores[:, :2], coordinates, pca.explained_variance_ratio_


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    train_cfg = OmegaConf.create(checkpoint['config'])
    key, epoch = checkpoint['recording'], checkpoint['epoch']
    directory = source / 'recordings' / key
    trials, units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    identity, states = assemble_latents(source, checkpoint, trials, units)
    print(f'Best checkpoint: epoch {epoch}; {len(units)} neurons, {len(trials)} trials', flush=True)
    joint, response = decoder_features(checkpoint, identity, states, cfg)
    with np.load(source / 'cache' / f'{key}.npz') as data:
        static_frame, trial_frame, pair_frame = metadata(trials, units, data['counts'].astype(np.float32),
                                                         data['baseline_hz'], train_cfg)
    # Latest cached predictions are comparable only when the best checkpoint is the final epoch.
    if epoch == train_cfg.epochs:
        for folder, split in [('training', 'train'), ('validation', 'validation')]:
            saved = np.load(source / folder / 'cache' / f'{key}_diagnostic_reconstruction.npy')
            np.testing.assert_allclose(response[trials.split.eq(split).to_numpy()], saved, atol=.025, rtol=.025)
    train_trials = np.flatnonzero(trials.split.eq('train'))
    train_pairs = np.flatnonzero(pair_frame.split.eq('train'))
    rng = np.random.default_rng(cfg.seed)
    count = min(cfg.umap.pair_fit_trials_per_neuron, len(train_trials))
    fit_pairs = np.sort(np.concatenate([rng.choice(train_trials, count, replace=False) * len(units) + neuron
                                        for neuron in range(len(units))]))
    pair_frame['umap_fit_point'] = False
    pair_frame.loc[fit_pairs, 'umap_fit_point'] = True
    static_frame['umap_fit_point'] = True
    trial_frame['umap_fit_point'] = trial_frame.split.eq('train')
    notes = {
        'static': 'One point = neuron. Rate contrasts use training trials, balancing the other task factor. Interaction = (LR − LO) − (RR − RO).',
        'trial': 'One point = trial. Projections fit on training trials; held-out trials outlined in black. All four conditions pooled.',
        'joint': 'One point = neuron × trial. Decoder hidden activity after combining both latents; no separately trained interaction code.',
        'response': 'One point = neuron × trial. Predicted 35-bin response: baseline-relative change / fixed training-derived neuron scale.',
    }
    titles = {'static': 'Static neuron latent (128D)', 'trial': 'Trial latent (64D)',
              'joint': 'Combined neuron–trial decoder representation (256D)',
              'response': 'Combined neuron–trial response shapes (35 bins)'}
    spaces = [('static', identity, static_frame, np.arange(len(units)), np.arange(len(units))),
              ('trial', states, trial_frame, train_trials, train_trials),
              ('joint', joint.reshape(-1, joint.shape[-1]), pair_frame.copy(), train_pairs, fit_pairs),
              ('response', response.reshape(-1, response.shape[-1]), pair_frame.copy(), train_pairs, fit_pairs)]
    summaries = []
    for name, values, frame, training, fitting in spaces:
        print(f'Mapping {name}: {values.shape}', flush=True)
        pcs, xy, variance = project(values, training, fitting, cfg, reduce_for_umap=name == 'joint')
        frame['pca_1'], frame['pca_2'] = pcs.T
        frame['umap_1'], frame['umap_2'] = xy.T
        frame.to_csv(output / f'{name}_coordinates.csv', index=False)
        pd.DataFrame(dict(component=np.arange(len(variance)) + 1, explained_variance_ratio=variance)).to_csv(
            output / f'{name}_pca_variance.csv', index=False)
        summary = dict(space=name, checkpoint_epoch=epoch, points=len(values), dimensions=values.shape[1],
            pca_fit_points=len(training), umap_fit_points=len(fitting), pc1_variance=variance[0],
            pc2_variance=variance[1], umap_input_retained_variance=variance.sum() if name == 'joint' else 1.)
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(output / 'projection_summary.csv', index=False)
        note = notes[name]
        if name in ('joint', 'response'):
            note += f' UMAP fit: {len(fitting):,} training pairs; remaining points transformed. Zero-spike trials retained.'
        if name == 'joint':
            note += f' UMAP input: {len(variance)} PCs ({variance.sum():.1%} variance).'
        plot_maps(frame, name, titles[name], note, variance, output, cfg)
        print(f'  Saved {name}; PC1+PC2={variance[:2].sum():.1%}', flush=True)
    sections = []
    for name in titles:
        sections.append(f'<h2 id="{name}">{escape(titles[name])}</h2><p>{escape(notes[name])}</p>' +
            ''.join(f'<figure><a href="{name}_{method}.png"><img src="{name}_{method}.png" alt="{name} {method}"></a></figure>'
                    for method in ('umap', 'pca')))
    (output / 'index.html').write_text('''<!doctype html><meta charset="utf-8">
<title>December 10 · Reconstruction latent maps</title>
<style>body{font:16px system-ui;max-width:1700px;margin:30px auto;padding:0 24px;color:#172033}img{width:100%}figure{margin:24px 0}p{line-height:1.6}nav{position:sticky;top:0;background:white;padding:14px;border-bottom:1px solid #ddd}a{margin-right:20px}</style>
<h1>December 10 · Static, trial, and combined representations</h1>
<nav><a href="#static">Static neurons</a><a href="#trial">Trials</a><a href="#joint">Combined decoder</a><a href="#response">Response shapes</a></nav>
''' + f'<p>Best validation checkpoint: epoch {epoch}. {len(units)} neurons, {len(trials)} trials, {len(pair_frame):,} neuron–trial pairs. '
    'Saved fixed-mask embeddings are reused; the model was not retrained. UMAP and PCA coordinates are independent between spaces, '
    'and identical across colorings within each map. Firing rates refer to −0.5 to +3 seconds from bout onset. '
    'Static selectivity colors use training trials only; static embeddings have no trial time or trial label. '
    'Trial embeddings summarize the whole population and therefore have no single cell type or anatomical region.</p>'
    '<p>PCA fits all available training points. Combined-hidden UMAP uses 32 unwhitened PCs; response UMAP uses all 35 bins. '
    'Both pair UMAPs fit a seeded, equal-per-neuron sample of training pairs and transform the remaining pairs. '
    'Held-out trials never fit the projections. Colors are descriptive overlays, not evidence of discrete biological classes. '
    'The combined decoder map includes both main effects and interactions; it is not an interaction-only decomposition. '
    '<a href="projection_summary.csv">Projection dimensions and retained variance</a>.</p>'
    + ''.join(sections))
    print(f'COMPLETED: {output / "index.html"}', flush=True)
