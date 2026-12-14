"""Equal-choice, equal-neuron outcome means from the observed probe response cache."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def run(source, seed=42, bootstrap_samples=2000):
    source = Path(source)
    output = source / 'cp_tagged_outcome_decoding'
    output.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    selected = metadata.ccf_acronym.eq('CP') & metadata.label.isin(['D1', 'D2'])
    units = metadata.loc[selected].reset_index(drop=True)
    reference = pd.read_csv(source / 'cp_contrast_decoding/neurons.csv')
    np.testing.assert_array_equal(units.id, reference.id)
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        curves = saved['observed_curves'][selected].reshape(len(units), 4, -1).astype(float)
    # Cached responses use 100-ms bins over -0.5 to +3 seconds, baseline-relative / neuron scale.
    if curves.shape[-1] != 35 or not np.isfinite(curves).all():
        raise ValueError('Expected finite 35-bin observed condition means.')
    if bootstrap_samples < 100:
        raise ValueError('Use at least 100 neuron-bootstrap samples.')
    time = -.5 + .1 * (np.arange(35) + .5)
    outcomes = np.stack([.5 * (curves[:, 0] + curves[:, 1]),
                         .5 * (curves[:, 2] + curves[:, 3])], axis=1)
    plot_outcome_groups(outcomes, units.label.to_numpy(), time, output,
                        'cp_d1_d2_outcome_response_shapes',
                        'December 10 · Tagged CP neurons · Observed responses', seed, bootstrap_samples)
    print(units.label.value_counts().to_string(), flush=True)


def plot_outcome_groups(outcomes, labels, time, output, filename, title, seed=42, bootstrap_samples=2000,
                        ylabel='Baseline-relative firing\n(neuron-scaled)'):
    """Plot equally weighted neuron responses, conditional on the supplied group labels."""
    labels = np.asarray(labels)
    if len(outcomes) != len(labels) or not np.isfinite(outcomes).all():
        raise ValueError('Invalid outcome responses or group labels.')
    rng = np.random.default_rng(seed)
    prefix = 'Predicted ' if np.any(np.char.startswith(labels.astype(str), 'Predicted ')) else ''
    colors = {prefix + 'D1': '#8534a0', prefix + 'D2': '#008637'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.19, top=.79, wspace=.15)
    records = []
    for label, color in colors.items():
        group = outcomes[labels == label]
        if not len(group):
            continue
        indices = rng.integers(0, len(group), size=(bootstrap_samples, len(group)))
        means = group.mean(0)
        low, high = np.quantile(group[indices].mean(1), [.025, .975], axis=0)
        for index, (ax, name) in enumerate(zip(axes, ['Reward', 'Omission'])):
            ax.fill_between(time, low[index], high[index], color=color, alpha=.16, linewidth=0)
            ax.plot(time, means[index], color=color, lw=2.3, label=label)
            records.extend(dict(cell_type=label, outcome=name.lower(), neurons=len(group), time_s=t,
                                mean=m, ci_lower=l, ci_upper=h)
                           for t, m, l, h in zip(time, means[index], low[index], high[index]))
    for ax, name in zip(axes, ['Reward', 'Omission']):
        ax.set_title(name, fontsize=14, pad=12)
        ax.axvline(0, color='#666666', lw=1, ls='--', zorder=0)
        ax.axhline(0, color='#aaaaaa', lw=.8, zorder=0)
        ax.set(xlim=(-.5, 3), xticks=[-.5, 0, 1, 2, 3])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(ylabel, fontsize=11)
    axes[0].legend(loc='upper right', frameon=True, facecolor='white', edgecolor='#dddddd')
    fig.supxlabel('Time from lick-bout onset (s)', fontsize=12, y=.04)
    fig.suptitle(title, fontsize=15, y=.97)
    path = output / f'{filename}.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(records).to_csv(output / f'{filename}.csv', index=False)
    print('Equal left/right choice weights; equal neuron weights; pointwise 95% neuron-bootstrap intervals.', flush=True)
    print(path.resolve(), flush=True)


def run_unscaled(source, seed=42, bootstrap_samples=2000):
    """Plot both groups in Hz using saved classifications, without refitting the probe."""
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml').data
    if len(cfg.recordings) != 1 or bootstrap_samples < 100:
        raise ValueError('Expected one recording and at least 100 bootstrap samples.')
    key = str(cfg.recordings[0].date)
    directory = source / 'recordings' / key
    units = pd.read_csv(directory / 'units.csv')
    trials = pd.read_csv(directory / 'trials.csv')
    with np.load(source / 'cache' / f'{key}.npz') as data:
        counts = data['counts'].astype(float)
        baseline = data['baseline_hz'].astype(float)
        scale = data['scale_hz'].astype(float)
    factor = round(cfg.response_bin_s / cfg.bin_size_s)
    rates = counts.reshape(len(trials), len(units), -1, factor).sum(-1) / cfg.response_bin_s
    delta_hz = rates - baseline[..., None]
    conditions = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
    masks = [trials.condition.eq(c).to_numpy() for c in conditions]
    if not all(mask.any() for mask in masks):
        raise ValueError('All four trial categories are required.')
    curves = np.stack([delta_hz[mask].mean(0) for mask in masks], axis=1)
    # Check that reversing the original per-neuron scaling recovers these Hz curves.
    reference = pd.read_csv(source / 'cell_type_decoding/neurons.csv')
    indices = units.set_index('id').index.get_indexer(reference.id)
    if (indices < 0).any():
        raise ValueError('Reference neuron IDs missing from recording.')
    with np.load(source / 'cell_type_decoding/cache/features.npz') as saved:
        scaled = saved['observed_curves'].reshape(len(reference), 4, -1)
    np.testing.assert_allclose(curves[indices], scaled * scale[indices, None, None], rtol=1e-5, atol=1e-6)
    outcomes = np.stack([.5 * (curves[:, 0] + curves[:, 1]),
                         .5 * (curves[:, 2] + curves[:, 3])], axis=1)
    time = cfg.response_start_s + cfg.response_bin_s * (np.arange(curves.shape[-1]) + .5)
    tagged = units.ccf_acronym.eq('CP') & units.label.isin(['D1', 'D2'])
    plot_outcome_groups(outcomes[tagged], units.loc[tagged, 'label'].to_numpy(), time,
                        source / 'cp_tagged_outcome_decoding', 'cp_d1_d2_outcome_response_shapes_hz',
                        'December 10 · Tagged CP neurons · Observed responses', seed, bootstrap_samples,
                        ylabel='Change from baseline firing rate (Hz)')

    output = source / 'cp_untagged_cell_type'
    prediction = pd.read_csv(output / 'untagged_cp_predictions.csv')
    untagged = units.ccf_acronym.eq('CP') & units.label.eq('Unlabeled')
    if prediction.id.duplicated().any() or set(prediction.id) != set(units.loc[untagged, 'id']):
        raise ValueError('Saved predictions do not match untagged CP neurons.')
    labels = prediction.set_index('id').loc[units.loc[untagged, 'id'], 'predicted_cell_type'].to_numpy()
    plot_outcome_groups(outcomes[untagged], labels, time, output,
                        'predicted_cp_d1_d2_outcome_response_shapes_hz',
                        'December 10 · Untagged CP neurons · Observed responses', seed, bootstrap_samples,
                        ylabel='Change from baseline firing rate (Hz)')
    print('Reused saved predicted cell types; no classifier refitting or label changes.', flush=True)
