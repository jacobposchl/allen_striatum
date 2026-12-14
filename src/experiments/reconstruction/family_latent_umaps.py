"""Reuse verified UMAP coordinates and overlay the original response-family assignments."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_map_plots import PALETTES
from src.experiments.reconstruction.conditional_group_plots import GROUP_COLORS
from src.experiments.reconstruction.response_template_transfer import nearest_templates


TRIAL_FIELDS = [('choice', 'Choice', 'category'), ('outcome', 'Outcome', 'category'),
    ('condition', 'Choice × outcome', 'category'), ('bout_duration_s', 'Lick-bout duration (s)', 'continuous'),
    ('recording_minute', 'Recording time (min)', 'continuous')]
STATIC_FIELDS = [('cell_type', 'Recorded cell type', 'category'), ('region', 'Anatomical region', 'category'),
                 ('firing_rate_hz', 'Mean response firing rate (Hz)', 'rate')]


def metadata_figure(frame, specs, title, point_label, output, cfg, columns, method='umap', variance=None):
    rows = int(np.ceil(len(specs) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.7 * rows), squeeze=False)
    points = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    large = len(points) > 1000
    size = .8 if large else 24
    x, y = points[f'{method}_1'].to_numpy(), points[f'{method}_2'].to_numpy()
    for ax, (field, label, kind) in zip(axes.flat, specs):
        values = points[field].to_numpy()
        if kind == 'category':
            palette = PALETTES[field]
            if set(values) - set(palette):
                raise ValueError(f'Unexpected labels in {field}')
            ax.scatter(x, y, c=points[field].map(palette), s=size, alpha=.7 if large else .9, linewidths=0)
            handles = [Line2D([], [], marker='o', ls='', color=color, markersize=5,
                label=key if field in ['region', 'cell_type'] else key.replace('_', ' · ').title())
                for key, color in palette.items() if key in values]
            ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2,
                      fontsize=9, frameon=False)
        else:
            colors = np.log1p(values) if kind == 'rate' else values
            artist = ax.scatter(x, y, c=colors, cmap='viridis',
                norm=Normalize(colors.min(), max(colors.max(), colors.min() + 1e-6)),
                s=size, alpha=.7 if large else .9, linewidths=0)
            bar = fig.colorbar(artist, ax=ax, location='bottom', fraction=.045,
                               pad=.24 if method == 'pca' else .13, shrink=.85)
            if kind == 'rate':
                ticks = np.array([0, 1, 5, 20, 100])
                ticks = ticks[(ticks >= values.min()) & (ticks <= values.max())]
                bar.set_ticks(np.log1p(ticks), labels=[f'{v:g}' for v in ticks])
            bar.ax.tick_params(labelsize=9)
        if point_label == 'trial':
            held = points.split.eq('validation').to_numpy()
            ax.scatter(x[held], y[held], s=size + 6, facecolors='none', edgecolors='#222222', linewidths=.6)
        ax.set_title(label, fontsize=13, pad=47 if kind == 'category' else 12)
        if method == 'pca':
            ax.set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})')
            ax.tick_params(labelsize=9)
        else:
            ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes.flat[len(specs):]:
        ax.remove()
    note = f'One point = {point_label} · Same {method.upper()} coordinates in every panel.'
    if point_label == 'trial':
        note += ' Black outlines: validation trials.'
    if any(s[2] == 'rate' for s in specs):
        note += '\nRates refer to −0.5 to +3 s from bout onset; rate colors use log(1 + Hz).'
        if point_label == 'neuron':
            note += ' Means use training trials.'
    fig.suptitle(f'December 10 · {title}\n{len(frame):,} points', fontsize=18, y=.99)
    fig.text(.5, .022, note, ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .075 if rows == 1 else .055, 1, .88 if rows == 1 else .92], h_pad=3.5)
    fig.savefig(output, dpi=cfg.dpi)
    plt.close(fig)


def family_figure(joint, means, output, cfg, method='umap', variance=None):
    fig = plt.figure(figsize=(21, 8.5))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.9, 1, 1, 1], left=.035, right=.985,
                          top=.86, bottom=.22, wspace=.34, hspace=.46)
    ax = fig.add_subplot(grid[:, 0])
    order = np.random.default_rng(cfg.seed).permutation(len(joint))
    points = joint.iloc[order]
    colors = np.array(GROUP_COLORS)[points.family.to_numpy() - 1]
    ax.scatter(points[f'{method}_1'], points[f'{method}_2'], c=colors, s=.85, alpha=.8, linewidths=0)
    ax.set_title(f'Joint decoder representation · 256D · {method.upper()}')
    if method == 'pca':
        ax.set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})')
        ax.tick_params(labelsize=9)
    else:
        ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], marker='o', ls='', color=GROUP_COLORS[k - 1], label=f'R{k}', markersize=6) for k in range(1, 7)]
    ax.legend(handles=handles, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.04), frameon=False)
    for k in range(1, 7):
        curve = means[means.family.eq(k)]
        panel = fig.add_subplot(grid[(k - 1) // 3, 1 + (k - 1) % 3])
        panel.plot(curve.time_s, curve.mean_predicted, color=GROUP_COLORS[k - 1], lw=2.5)
        panel.plot(curve.time_s, curve.mean_observed, color='#333333', lw=1.3, ls='--')
        panel.axvline(0, color='#16a34a', lw=.9)
        panel.axhline(0, color='#bbbbbb', lw=.7)
        count = int(curve.neuron_trials.iloc[0])
        panel.set_title(f'R{k} · {count:,} neuron–trials ({count / len(joint):.1%})', fontsize=11, color=GROUP_COLORS[k - 1])
        panel.set_xlabel('Time from bout onset (s)', fontsize=10)
        if k in [1, 4]:
            panel.set_ylabel('Change from baseline / neuron scale', fontsize=9)
        panel.spines[['top', 'right']].set_visible(False)
        panel.tick_params(labelsize=9)
    fig.suptitle('December 10 · Response families in the joint neuron–trial representation', fontsize=19, y=.98)
    fig.legend(handles=[Line2D([], [], color='#555555', lw=2.5, label='Mean reconstructed response (family color)'),
                        Line2D([], [], color='#333333', lw=1.3, ls='--', label='Mean observed response')],
               loc='lower center', bbox_to_anchor=(.67, .095), ncol=2, frameon=False, fontsize=11)
    fig.text(.5, .025, 'Existing R1–R6 families: each neuron–trial is assigned by its reconstructed 35-bin response, not by clustering plotted coordinates.\n'
             'Curves average the points assigned to each family; y-scales vary across panels. Observed curves include encoder-visible bins and are descriptive, not a held-out validation test.\n'
             f'Joint {method.upper()} coordinates are identical to the metadata figure. No new clustering or model training.', ha='center', fontsize=10)
    fig.savefig(output, dpi=cfg.dpi)
    plt.close(fig)


def add_joint_pca(cfg):
    """Add PCA views to the existing gallery, preserving all UMAP figures."""
    source, maps, output = Path(cfg.source), Path(cfg.maps), Path(cfg.output)
    means = pd.read_csv(output / 'response_family_mean_curves.csv')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    summary = pd.read_csv(maps / 'projection_summary.csv').set_index('space')
    if int(summary.loc['joint', 'checkpoint_epoch']) != checkpoint['epoch']:
        raise ValueError('PCA coordinates and best checkpoint differ')
    key = checkpoint['recording']
    trials = pd.read_csv(source / 'recordings' / key / 'trials.csv')
    units = pd.read_csv(source / 'recordings' / key / 'units.csv')
    joint = pd.read_csv(maps / 'joint_coordinates.csv')
    np.testing.assert_array_equal(joint.stored_trial_index, np.repeat(trials.stored_trial_index, len(units)))
    np.testing.assert_array_equal(joint.unit_id, np.tile(units.id, len(trials)))
    if not np.isfinite(joint[['pca_1', 'pca_2']]).all().all():
        raise ValueError('Nonfinite PCA coordinates')
    joint['bout_duration_s'] = joint.stored_trial_index.map(trials.set_index('stored_trial_index').bout_duration_s)
    sequences = pd.read_csv(source / 'local_response_validation/response_family_sequences.csv').set_index('id')
    joint['family'] = sequences.loc[units.id, [f'trial_{i + 1}' for i in range(len(trials))]].to_numpy().T.ravel()
    if not np.isin(joint.family, np.arange(1, 7)).all():
        raise ValueError('Invalid family assignment')
    counts = means.groupby('family').neuron_trials.first()
    np.testing.assert_array_equal(joint.family.value_counts().sort_index(), counts.sort_index())
    variance = pd.read_csv(maps / 'joint_pca_variance.csv').explained_variance_ratio.to_numpy()
    specs = TRIAL_FIELDS + STATIC_FIELDS[:2] + [('firing_rate_hz', 'Observed response firing rate (Hz)', 'rate')]
    metadata_figure(joint, specs, 'Joint decoder PCA · 256D', 'neuron × trial',
                    output / 'joint_decoder_metadata_pca.png', cfg, 4, method='pca', variance=variance)
    family_figure(joint, means, output / 'joint_decoder_families_and_responses_pca.png', cfg, method='pca', variance=variance)
    page = output / 'index.html'
    content = page.read_text()
    start, end = '<!-- joint-pca-start -->', '<!-- joint-pca-end -->'
    section = f'''{start}<h2>Joint decoder PCA</h2>
<p>The PCA fits all {int(summary.loc['joint', 'pca_fit_points']):,} training neuron–trial representations in their original 256-dimensional scale.
Validation points are transformed using the same fit. PC1 explains {variance[0]:.2%} and PC2 {variance[1]:.2%}; together {variance[:2].sum():.2%}
of training representation variance. Colors do not enter the PCA fit. Family assignments and response averages are identical to the UMAP figure.</p>
<a href="joint_decoder_metadata_pca.png"><img src="joint_decoder_metadata_pca.png"></a>
<a href="joint_decoder_families_and_responses_pca.png"><img src="joint_decoder_families_and_responses_pca.png"></a>{end}'''
    if start in content:
        first, rest = content.split(start, 1)
        _, last = rest.split(end, 1)
        content = first + section + last
    else:
        content += section
    page.write_text(content)
    print(f'PCA figures added: PC1={variance[0]:.2%}, PC2={variance[1]:.2%}; total={variance[:2].sum():.2%}.', flush=True)


def run(cfg):
    source, maps, output = Path(cfg.source), Path(cfg.maps), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    train_cfg = OmegaConf.create(checkpoint['config'])
    summary = pd.read_csv(maps / 'projection_summary.csv').set_index('space')
    if not summary.checkpoint_epoch.eq(checkpoint['epoch']).all() or checkpoint['epoch'] != train_cfg.epochs:
        raise ValueError('Saved UMAPs and final response caches must match the best checkpoint')
    key = checkpoint['recording']
    trials = pd.read_csv(source / 'recordings' / key / 'trials.csv')
    units = pd.read_csv(source / 'recordings' / key / 'units.csv')
    if checkpoint['unit_ids'] != units.id.astype(int).tolist() or checkpoint['trial_split'] != trials.split.tolist():
        raise ValueError('Checkpoint and cached metadata order disagree')
    trial = pd.read_csv(maps / 'trial_coordinates.csv')
    static = pd.read_csv(maps / 'static_coordinates.csv')
    joint = pd.read_csv(maps / 'joint_coordinates.csv')
    if joint.duplicated(['stored_trial_index', 'unit_id']).any():
        raise ValueError('Duplicate neuron–trial coordinates')
    np.testing.assert_array_equal(joint.stored_trial_index, np.repeat(trials.stored_trial_index, len(units)))
    np.testing.assert_array_equal(joint.unit_id, np.tile(units.id, len(trials)))
    joint['bout_duration_s'] = joint.stored_trial_index.map(trials.set_index('stored_trial_index').bout_duration_s)
    if joint.bout_duration_s.isna().any():
        raise ValueError('Missing lick-bout durations')
    prediction = np.empty((len(trials), len(units), 35), np.float32)
    for folder, split in [('training', 'train'), ('validation', 'validation')]:
        prediction[trials.split.eq(split)] = np.load(source / folder / 'cache' / f'{key}_diagnostic_reconstruction.npy')
    with np.load(source / 'cache' / f'{key}.npz') as data:
        factor = round(train_cfg.data.response_bin_s / train_cfg.data.bin_size_s)
        rates = data['counts'].reshape(len(trials), len(units), -1, factor).sum(-1) / train_cfg.data.response_bin_s
        observed = (rates - data['baseline_hz'][..., None]) / data['scale_hz'][None, :, None]
    templates = pd.read_csv(source / 'conditional_response_groups' / 'response_templates.csv')
    family = nearest_templates(prediction, templates.iloc[:, 1:].to_numpy(np.float32).T)[0] + 1
    # Verify correspondence with the already published family time series.
    sequences = pd.read_csv(source / 'local_response_validation/response_family_sequences.csv').set_index('id')
    columns = [f'trial_{i + 1}' for i in range(len(trials))]
    np.testing.assert_array_equal(family, sequences.loc[units.id, columns].to_numpy().T)
    joint['family'] = family.ravel()
    means = []
    for k in range(1, 7):
        mask = family == k
        predicted_curve, observed_curve = prediction[mask].mean(0), observed[mask].mean(0)
        means.extend(dict(family=k, time_s=t, neuron_trials=int(mask.sum()), mean_predicted=p, mean_observed=o)
            for t, p, o in zip(templates.iloc[:, 0], predicted_curve, observed_curve))
    means = pd.DataFrame(means)
    means.to_csv(output / 'response_family_mean_curves.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    metadata_figure(trial, TRIAL_FIELDS, 'Trial latent UMAP · 64D', 'trial', output / 'trial_latent_umap.png', cfg, 3)
    print('Saved trial latent UMAP.', flush=True)
    metadata_figure(static, STATIC_FIELDS, 'Static neuron latent UMAP · 128D', 'neuron', output / 'static_neuron_umap.png', cfg, 3)
    print('Saved static neuron UMAP.', flush=True)
    joint_fields = TRIAL_FIELDS + STATIC_FIELDS[:2] + [('firing_rate_hz', 'Observed response firing rate (Hz)', 'rate')]
    metadata_figure(joint, joint_fields, 'Joint decoder UMAP · 256D', 'neuron × trial', output / 'joint_decoder_metadata_umap.png', cfg, 4)
    family_figure(joint, means, output / 'joint_decoder_families_and_responses.png', cfg)
    print('Saved joint metadata and family UMAPs; family assignments exactly match existing sequences.', flush=True)
    figures = [('trial_latent_umap', 'Trial latents'), ('static_neuron_umap', 'Static neuron latents'),
               ('joint_decoder_metadata_umap', 'Joint decoder representation: metadata'),
               ('joint_decoder_families_and_responses', 'Joint decoder representation: response families')]
    sections = ''.join(f'<h2>{label}</h2><a href="{name}.png"><img src="{name}.png"></a>' for name, label in figures)
    (output / 'index.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>December 10 latent UMAPs and response families</title>
<style>body{{font:17px system-ui;max-width:1700px;margin:30px auto;padding:20px}}img{{width:100%}}p{{max-width:1200px;line-height:1.5}}</style>
<h1>December 10: latent UMAPs and response families</h1>
<p>Best checkpoint: epoch {checkpoint['epoch']}. 318 neurons, 523 trials, and 166,314 neuron–trial points.
Coordinates are reused from the verified existing maps. No retraining or reclustering. Each representation has its own UMAP;
coordinates are identical across colorings within a representation. Joint metadata and family figures use exactly the same coordinates.</p>
<p>Trial UMAP fits 444 training trials and transforms 79 validation trials. Static UMAP uses all 318 neuron embeddings.
Joint UMAP uses 32 unwhitened PCs of the 256-dimensional decoder representation, retaining {summary.loc['joint', 'umap_input_retained_variance']:.1%} variance.
It fits 31,800 training pairs (100 per neuron) and transforms the remaining points. Saved UMAP: 30 neighbors, minimum distance 0.15, seed 42.
No task metadata or family labels are inputs to UMAP.</p>
<p>Family assignments are nearest R1–R6 templates in the reconstructed 35-bin response space and exactly match the existing neuron-family time series.
Average curves summarize all assigned neuron–trial pairs. Solid: predicted responses. Dashed: observed baseline-relative responses using training-derived neuron scales.
Observed averages include bins that were visible to the model; this figure visualizes family content, not independent reconstruction accuracy.
UMAP proximity is descriptive and does not establish discrete biological classes.</p>{sections}
<p><a href="response_family_mean_curves.csv">Mean response curves</a> · <a href="../latent_maps/projection_summary.csv">Projection provenance</a></p>''')
    print(f'Completed: {output / "index.html"}', flush=True)
