"""Pool regular NuCLR trial embeddings by neuron and condition before UMAP."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from umap import UMAP

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def run(cfg):
    grouping = cfg.get('group_by', 'choice_outcome')
    if grouping not in ('choice_outcome', 'outcome'):
        raise ValueError('group_by must be choice_outcome or outcome')
    conditions = ('reward', 'omission') if grouping == 'outcome' else CONDITIONS
    percentile = cfg.get('exclude_rate_percentile')
    if percentile is not None and not 0 <= float(percentile) < 100:
        raise ValueError('exclude_rate_percentile must be in [0, 100), or null')
    source, output = Path(cfg.source), Path(cfg.output)
    saved = OmegaConf.load(source / 'config.yaml')
    cache_cfg = OmegaConf.load(source / 'cache/config.yaml')
    for field in ('checkpoint_identity', 'source_identity', 'input_counts_sha256'):
        if saved[field] != cache_cfg[field]:
            raise ValueError(f'Embedding cache differs from source provenance: {field}')
    units = pd.read_csv(Path(saved.source) / 'units.csv')
    trials = pd.read_csv(Path(saved.source) / 'trials.csv')
    with np.load(source / 'cache/cue_embeddings.npz') as cache:
        np.testing.assert_array_equal(cache['unit_id'], units.id)
        np.testing.assert_array_equal(cache['stored_trial_index'], trials.stored_trial_index)
        embeddings = cache['embedding'].astype(np.float64)
        phase_counts = cache['phase_counts']
    if embeddings.shape[:2] != (len(trials), len(units)) or phase_counts.shape != (len(trials), len(units), 2):
        raise ValueError('Unexpected cache dimensions')
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    if not np.isfinite(embeddings).all() or (norms == 0).any():
        raise ValueError('Invalid trial embeddings')
    embeddings /= norms
    duration = float(saved.before_s + saved.after_s)
    rates = phase_counts.sum(-1) / duration
    cutoff = 0.0 if percentile is None else float(np.percentile(rates, float(percentile)))
    active = rates > cutoff
    if not trials.animal_response.isin([0, 1]).all() or not trials.rewarded.isin([0, 1]).all():
        raise ValueError('Expected valid left/right reward/omission trials')
    labels = np.where(trials.rewarded.eq(1), 'reward', 'omission')
    if grouping == 'choice_outcome':
        labels = np.char.add(np.where(trials.animal_response.eq(0), 'left_', 'right_'), labels)
    support = np.stack([active[labels == condition].sum(0) for condition in conditions])
    complete = (support > 0).all(0)
    if not complete.any():
        raise ValueError('No neurons have retained trials in every condition')
    retained_units = units.loc[complete].reset_index(drop=True)
    omitted = units.loc[~complete, ['id', 'ccf_acronym', 'label']].copy()
    for index, condition in enumerate(conditions):
        omitted[f'{condition}_active_trials'] = support[index, ~complete]
    records, pooled = [], []
    for condition in conditions:
        trial_rows = labels == condition
        vectors = embeddings[trial_rows][:, complete]
        mask = active[trial_rows][:, complete]
        counts = mask.sum(0)
        means = np.einsum('tud,tu->ud', vectors, mask) / counts[:, None]
        # Independent means check both grouping and zero-spike exclusion.
        for unit in range(len(retained_units)):
            np.testing.assert_allclose(means[unit], vectors[mask[:, unit], unit].mean(0), atol=1e-12)
        lengths = np.linalg.norm(means, axis=-1, keepdims=True)
        if not np.isfinite(means).all() or (lengths == 0).any():
            raise ValueError('Invalid pooled embeddings')
        pooled.append(means / lengths)
        records.append(pd.DataFrame({
            'unit_id': retained_units.id, 'global_unit_id': retained_units.global_unit_id,
            'condition': condition, 'region': retained_units.ccf_acronym,
            'cell_label': retained_units.label, 'trials_averaged': counts,
        }))
    frame = pd.concat(records, ignore_index=True)
    pooled = np.concatenate(pooled)
    assert frame.groupby('unit_id').size().eq(len(conditions)).all()
    assert not frame.duplicated(['unit_id', 'condition']).any()
    assert frame.trials_averaged.sum() == active[:, complete].sum()
    print(f'Pooling {frame.trials_averaged.sum():,} active neuron–trial windows across '
          f'{len(trials)} trials into {len(frame):,} points ({complete.sum()} neurons × {len(conditions)} conditions).', flush=True)
    print(f'Excluded {len(omitted)} neurons without retained trials in every condition; rate cutoff {cutoff:g} Hz.', flush=True)
    coordinates = UMAP(n_neighbors=int(cfg.neighbors), min_dist=float(cfg.min_dist),
                       metric='cosine', random_state=int(cfg.seed), n_jobs=1).fit_transform(pooled)
    if coordinates.shape != (len(frame), 2) or not np.isfinite(coordinates).all():
        raise ValueError('Invalid UMAP coordinates')
    frame['umap_1'], frame['umap_2'] = coordinates.T
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / 'neuron_condition_umap_coordinates.csv', index=False)
    omitted.to_csv(output / 'excluded_neurons.csv', index=False)
    cache_dir = output / 'cache'
    cache_dir.mkdir(exist_ok=True)
    np.savez_compressed(cache_dir / 'pooled_embeddings.npz', embedding=pooled,
                        unit_id=frame.unit_id.to_numpy(), condition=frame.condition.to_numpy(dtype=str),
                        trials_averaged=frame.trials_averaged.to_numpy())
    cfg.checkpoint_identity = saved.checkpoint_identity
    cfg.source_identity = saved.source_identity
    cfg.input_counts_sha256 = saved.input_counts_sha256
    cfg.pooling = 'Mean of unit-normalized trial embeddings per neuron and condition; then normalize mean'
    cfg.rate_cutoff_hz = cutoff
    cfg.trial_selection = f'All cached valid cue trials; retain window firing rate strictly above {cutoff:g} Hz'
    cfg.unit_selection = f'At least one retained trial in each of {len(conditions)} conditions'
    OmegaConf.save(cfg, output / 'config.yaml')
    plot_pooled(frame, cfg, len(trials), len(omitted))


def plot_pooled(frame, cfg, n_trials, excluded_neurons):
    """Draw saved coordinates, pairing reward and omission points by unit ID."""
    grouping = cfg.get('group_by', 'choice_outcome')
    percentile = cfg.get('exclude_rate_percentile')
    cutoff = float(cfg.rate_cutoff_hz)
    output = Path(cfg.output)
    pairs = []
    if grouping == 'outcome':
        if frame.duplicated(['unit_id', 'condition']).any():
            raise ValueError('Duplicate neuron–outcome points')
        reward = frame.loc[frame.condition.eq('reward')].set_index('unit_id')
        omission = frame.loc[frame.condition.eq('omission')].set_index('unit_id')
        if set(reward.index) != set(omission.index):
            raise ValueError('Every neuron must have both reward and omission points')
        pairs = zip(reward[['umap_1', 'umap_2']].to_numpy(),
                    omission.loc[reward.index, ['umap_1', 'umap_2']].to_numpy())
        pairs = list(pairs)
    palettes = {
        'condition': {'left_reward': '#0072b2', 'left_omission': '#56b4e9',
                      'right_reward': '#d55e00', 'right_omission': '#e8b15d'},
        'region': {'CP': '#c99419', 'ACB': '#334b62'},
        'cell_label': {'D1': '#7b3294', 'D2': '#008837', 'Unlabeled': '#bdbdbd'},
    }
    if grouping == 'outcome':
        palettes['condition'] = {'reward': '#009e73', 'omission': '#8b439a'}
    titles = ['Reward / omission' if grouping == 'outcome' else 'Choice and outcome',
              'Anatomical region', 'Recorded cell type']
    part = frame.iloc[np.random.default_rng(cfg.seed).permutation(len(frame))]
    fig, axes = plt.subplots(1, 3, figsize=tuple(cfg.figure_size), sharex=True, sharey=True)
    for ax, field, title in zip(axes, palettes, titles):
        palette = palettes[field]
        if not part[field].isin(palette).all():
            raise ValueError(f'Unexpected {field} label')
        for start, stop in pairs:
            ax.annotate('', xy=stop, xytext=start,
                        arrowprops=dict(arrowstyle='->', color='#656565', alpha=.65,
                                        linewidth=.7, mutation_scale=8, shrinkA=2, shrinkB=2),
                        zorder=2)
        ax.scatter(part.umap_1, part.umap_2, c=part[field].map(palette), s=23,
                   alpha=.8, edgecolors='white', linewidths=.2, zorder=3)
        ax.legend(handles=[Line2D([], [], marker='o', linestyle='', color=color,
                                  label=(name.replace('_', ' ').capitalize() if field == 'condition'
                                         else 'Untagged' if name == 'Unlabeled' else name))
                           for name, color in palette.items()], frameon=False, fontsize=11, loc='best')
        ax.set(title=title, xlabel='UMAP 1', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('UMAP 2')
    grouping_title = 'Reward and omission averages per neuron' if grouping == 'outcome' else 'Four condition averages per neuron'
    fig.suptitle(f'December 10 · Regular NuCLR · {grouping_title}\n'
                 f'{frame.unit_id.nunique()} neurons · {len(frame):,} points · One shared UMAP', fontsize=19)
    fig.tight_layout(rect=(0, .16, 1, .89))
    grouping_note = 'outcome, pooling left/right choices' if grouping == 'outcome' else 'choice–outcome condition'
    filter_note = (f'Window rate > pooled P{percentile:g} ({cutoff:g} Hz).' if percentile is not None
                   else f'Window rate > {cutoff:g} Hz.')
    arrow_note = ' Arrows: reward → omission for each neuron.' if grouping == 'outcome' else ''
    fig.text(.04, .055,
             f'One point = mean unit-normalized 128D embedding of one neuron for one {grouping_note}; UMAP fitted after pooling.\n'
             f'All {n_trials} cached cue-aligned trials considered; −0.5 to +3 s. Equal weight per retained trial. {filter_note}\n'
             f'{excluded_neurons} neurons lacking retained trials in at least one condition omitted. Same coordinates in every panel.{arrow_note}',
             fontsize=11, linespacing=1.5)
    filename = 'neuron_condition_umap_arrows.png' if grouping == 'outcome' else 'neuron_condition_umap.png'
    figure_path = output / filename
    fig.savefig(figure_path, dpi=int(cfg.dpi), facecolor='white')
    plt.close(fig)
    print(f'Saved {figure_path}', flush=True)
