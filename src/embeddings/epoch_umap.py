"""Comparable neuron UMAP annotations for saved NuCLR training milestones."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import checkpoint_identity, checkpoint_run_dir, load_model
from src.data.dataset import BrainsetsDataset
from src.data.io import require_compute
from src.embeddings.identity_pilot import extract


def plot(frame, epoch, cfg, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D

    palettes = {
        'animal': dict(zip(sorted(frame.animal.unique()), plt.get_cmap('tab10').colors)),
        'session_label': dict(zip(sorted(frame.session_label.unique()), plt.get_cmap('tab20').colors)),
        'label': {'Unlabeled': '#CCD1D7', 'D1': '#2378B5', 'D2': '#E58928'},
    }
    unknown = set(frame.label.unique()) - set(palettes['label'])
    palettes['label'].update(zip(sorted(unknown), plt.get_cmap('Set2').colors))
    fields = [('sampled_firing_rate_hz', 'Firing rate'), ('label', 'Cell type'),
              ('animal', 'Animal'), ('session_label', 'Session'),
              ('ccf_ml', 'CCF ML'), ('ccf_ap', 'CCF AP'), ('ccf_dv', 'CCF DV')]
    fig, axes = plt.subplots(2, 4, figsize=(23, 11))
    shuffled = frame.iloc[np.random.default_rng(0).permutation(len(frame))]
    for ax, (field, title) in zip(axes.flat, fields):
        points = shuffled
        if field == 'label':
            points = pd.concat([points[points.label.eq('Unlabeled')], points[points.label.ne('Unlabeled')]])
        if field in palettes:
            palette = palettes[field]
            ax.scatter(points.umap_1, points.umap_2, c=points[field].map(palette),
                       s=12, linewidths=0, alpha=.85)
            handles = [Line2D([], [], marker='o', linestyle='', color=color, markersize=5,
                              label=f'{label} ({frame[field].eq(label).sum()})')
                       for label, color in palette.items() if frame[field].eq(label).any()]
            if field == 'session_label':
                axes[1, 3].legend(handles=handles, loc='upper left', frameon=False,
                                  title='Session · animal (neurons)', fontsize=10)
            else:
                ax.legend(handles=handles, loc='best', frameon=True, fontsize=9)
        else:
            values = points[field].to_numpy(float)
            valid = np.isfinite(values)
            if field == 'sampled_firing_rate_hz':
                valid &= values > 0
            ax.scatter(points.umap_1, points.umap_2, c='#CCD1D7', s=12, linewidths=0)
            finite = values[valid]
            if len(finite):
                norm = (LogNorm(finite.min(), finite.max()) if field == 'sampled_firing_rate_hz'
                        else Normalize(finite.min(), finite.max()))
                dots = ax.scatter(points.umap_1.to_numpy()[valid], points.umap_2.to_numpy()[valid],
                                  c=finite, cmap='viridis', norm=norm, s=12, linewidths=0)
                bar = fig.colorbar(dots, ax=ax, fraction=.045, pad=.025)
                bar.set_label('Hz (log scale)' if field == 'sampled_firing_rate_hz' else 'µm')
            if (~valid).any():
                title += f' · {(~valid).sum()} missing/zero (gray)'
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    axes[1, 3].axis('off')
    settings = cfg.identity_analysis
    fig.suptitle(f'NuCLR · epoch {epoch} · CP/ACB · {cfg.sampling.duration:g}s windows · '
                 f'{cfg.model.dropout:.0%} dropout', fontsize=23, weight='bold', y=.98)
    fig.text(.5, .935, f'{len(frame):,} neurons · {frame.recording_id.nunique()} sessions · '
             f'{frame.animal.nunique()} animals · same UMAP coordinates in all seven panels',
             ha='center', fontsize=13)
    fig.text(.04, .025,
             f'Mean 128D neuron embeddings over up to {settings.windows_per_session} fixed windows/session; '
             'firing rate includes silent windows.\n'
             f'Cosine UMAP: {settings.neighbors} neighbors, min_dist={settings.min_dist}, seed={settings.seed}. '
             'Separate fit per epoch; axes are not directly aligned across epochs.\n'
             'All 11 training sessions included. CCF ML uses original coordinates in both hemispheres. '
             'Colors and numerical scales are consistent across epochs.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.04, right=.98, bottom=.12, top=.88, wspace=.30, hspace=.25)
    fig.savefig(output/'umap_annotations.png', dpi=160, facecolor='white')
    plt.close(fig)


def plot_recording_size(run_dir, epochs):
    """Recolor saved epoch maps by the training manifest's selected unit count."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    run_dir = Path(run_dir).resolve()
    manifest = pd.read_csv(run_dir/'data_manifest.csv', dtype={'animal': str})
    manifest = manifest.loc[manifest.status.eq('ready')].set_index('id', verify_integrity=True)
    counts = manifest.n_units
    if counts.empty or (counts <= 0).any():
        raise ValueError('Expected positive selected neuron counts in the training manifest')
    output = run_dir/'epoch_umaps'
    frames = [pd.read_csv(output/f'epoch_{epoch:04d}'/'neuron_coordinates.csv') for epoch in epochs]
    for frame in frames:
        pd.testing.assert_frame_equal(frames[0][['recording_id', 'source_unit_row']],
                                      frame[['recording_id', 'source_unit_row']])
        actual_counts = frame.groupby('recording_id').size().sort_index()
        pd.testing.assert_series_equal(actual_counts, counts.sort_index(), check_names=False)
        if not np.isfinite(frame[['umap_1', 'umap_2']]).all().all():
            raise ValueError('Expected finite saved UMAP coordinates')
    norm = Normalize(counts.min(), counts.max())
    rows = (len(epochs)+3)//3
    fig, axes = plt.subplots(rows, 3, figsize=(18, rows*5.5), squeeze=False)
    order = np.random.default_rng(0).permutation(len(frames[0]))
    for ax, frame, epoch in zip(axes.flat, frames, epochs):
        points = frame.iloc[order]
        ax.scatter(points.umap_1, points.umap_2, c=points.recording_id.map(counts),
                   norm=norm, cmap='viridis', s=15, linewidths=0)
        ax.set(title=f'Epoch {epoch}', xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    legend_ax = axes.flat[len(epochs)]
    legend_ax.axis('off')
    labels = [f'{row.session[:10]} · {row.animal}' for row in manifest.itertuples()]
    table = legend_ax.table(cellText=list(zip(labels, counts.astype(str))),
                            colLabels=['Recording: date · animal', 'Selected neurons'],
                            loc='center', cellLoc='left', colWidths=[.70, .30], bbox=[0, .08, 1, .84])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor('#E2E6EA')
        if row == 0:
            cell.set_facecolor('#EFF2F5')
            cell.set_text_props(weight='bold')
        elif column == 1:
            cell.set_facecolor(plt.get_cmap('viridis')(norm(counts.iloc[row-1])))
            cell.set_text_props(color='white' if norm(counts.iloc[row-1]) < .65 else 'black')
    for ax in list(axes.flat)[len(epochs)+1:]:
        ax.axis('off')
    fig.suptitle('NuCLR UMAP · number of selected neurons per recording', fontsize=22, weight='bold', y=.98)
    fig.text(.5, .94, f'{len(frames[0]):,} CP/ACB neurons · {len(manifest)} recordings · '
             '20-second windows · 50% dropout', ha='center', fontsize=13)
    color_ax = fig.add_axes([.925, .23, .014, .53])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), cax=color_ax)
    bar.set_label('Selected CP/ACB neurons in recording', fontsize=12)
    bar.set_ticks(np.linspace(counts.min(), counts.max(), 5).round().astype(int))
    fig.text(.045, .025, 'Each dot is one neuron; its color is the total selected neuron count in its recording. '
             f'Counts range from {counts.min()} to {counts.max()} and use a shared linear scale.\n'
             'Original UMAP coordinates reused at each epoch. Matched neurons and sampled windows across epochs; '
             'UMAP axes are independently fitted and are not aligned.', fontsize=11, color='#526171')
    fig.subplots_adjust(left=.045, right=.88, top=.88, bottom=.12, wspace=.20, hspace=.27)
    path = output/'recording_neuron_count_across_epochs.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)


def run(checkpoint):
    require_compute()
    checkpoint = Path(checkpoint).resolve()
    model, config, saved = load_model(checkpoint, device='cuda')
    cfg = OmegaConf.create(config)
    epoch = int(saved['epoch'])
    torch.set_num_threads(cfg.cpu_threads)
    dataset = BrainsetsDataset(cfg.data, cfg.get('cohort'))
    if dataset.fingerprint != saved['data_fingerprint']:
        raise ValueError('Analysis data or selection differs from the training checkpoint')
    run_dir = checkpoint_run_dir(checkpoint)
    output = run_dir/'epoch_umaps'/f'epoch_{epoch:04d}'
    output.mkdir(parents=True, exist_ok=False)
    baseline = run_dir/'identity_analysis'
    baseline_metadata = pd.read_csv(baseline/'unit_metadata.csv', dtype={'animal': str})
    baseline_provenance = json.loads((baseline/'provenance.json').read_text())
    if baseline_provenance['data_fingerprint'] != dataset.fingerprint:
        raise ValueError('Baseline data differs from the checkpoint')
    if baseline_provenance['analysis'] != OmegaConf.to_container(cfg.identity_analysis, resolve=True):
        raise ValueError('Window sampling settings differ from the baseline')
    if epoch == 10:
        if baseline_provenance['encoder_signature'] != checkpoint_identity(checkpoint)['encoder_signature']:
            raise ValueError('Baseline embeddings came from a different checkpoint')
        keep = baseline_metadata.included_in_analysis.to_numpy(bool)
        frame = baseline_metadata.loc[keep].reset_index(drop=True)
        with np.load(baseline/'neuron_embeddings.npz') as arrays:
            embeddings = arrays['trained'][keep]
    else:
        frame, embeddings = extract([model], dataset, cfg, output)
        windows = pd.read_csv(output/'sampled_windows.csv')
        pd.testing.assert_frame_equal(windows, pd.read_csv(baseline/'sampled_windows.csv'))
        expected = baseline_metadata.loc[baseline_metadata.included_in_analysis].reset_index(drop=True)
        columns = ['recording_id', 'source_unit_row', 'label', 'animal', 'session_label',
                   'sampled_firing_rate_hz', 'ccf_ml', 'ccf_ap', 'ccf_dv']
        pd.testing.assert_frame_equal(frame[columns], expected[columns], check_dtype=False)
    del model
    torch.cuda.empty_cache()
    if not np.isfinite(embeddings).all() or not (np.linalg.norm(embeddings, axis=1) > 0).all():
        raise ValueError('Expected finite nonzero embeddings')
    from umap import UMAP
    settings = cfg.identity_analysis
    xy = UMAP(n_neighbors=min(settings.neighbors, len(frame)-1), min_dist=settings.min_dist,
              metric='cosine', random_state=settings.seed, n_jobs=1).fit_transform(embeddings)
    frame[['umap_1', 'umap_2']] = xy
    frame.to_csv(output/'neuron_coordinates.csv', index=False)
    plot(frame, epoch, cfg, output)
    (output/'provenance.json').write_text(json.dumps({
        **checkpoint_identity(checkpoint), 'epoch': epoch, 'data_fingerprint': dataset.fingerprint,
        'baseline_analysis': str(baseline), 'matched_windows_and_units': True,
        'analysis': OmegaConf.to_container(settings, resolve=True),
        'units': len(frame), 'sessions': int(frame.recording_id.nunique()),
        'umap': {'metric': 'cosine', 'n_components': 2, 'separate_fit_per_epoch': True},
    }, indent=2)+'\n')
    print(f'Completed epoch {epoch} UMAP: {output / "umap_annotations.png"}', flush=True)

