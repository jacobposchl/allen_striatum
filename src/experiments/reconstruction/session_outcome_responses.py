"""Observed cross-session outcome contrasts with neuron-level uncertainty."""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.data.recording import Recording
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
COLORS = {'D1': '#8638a6', 'D2': '#138a4c'}


def condition_curves(values, trials):
    return np.stack([values[trials.condition.eq(c).to_numpy()].mean(0) for c in CONDITIONS], axis=1)


def outcome(curves):
    return .5 * (curves[:, 0] + curves[:, 1] - curves[:, 2] - curves[:, 3])


def load_session(selection, cfg):
    source = Path(selection.source)
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    directory = source / 'recordings' / checkpoint['recording']
    trials, all_units = pd.read_csv(directory / 'trials.csv'), pd.read_csv(directory / 'units.csv')
    selected = (all_units.ccf_acronym.eq('CP') & all_units.label.isin(COLORS)).to_numpy()
    units = all_units.loc[selected].reset_index(drop=True)
    identity, states = assemble_latents(source, checkpoint, trials, all_units)
    joint, predicted = decoder_features(checkpoint, identity, states, cfg)
    del joint
    predicted = predicted[:, selected].astype(float)
    settings = checkpoint['config']['data']
    if not np.isclose(settings['response_bin_s'], cfg.bin_s):
        raise ValueError('Configured bin size differs from model response bins.')
    with np.load(source / 'cache' / f'{checkpoint["recording"]}.npz') as cached:
        counts = cached['counts'][:, selected].astype(float)
        baseline = cached['baseline_hz'][:, selected].astype(float)
        scale = cached['scale_hz'][selected].astype(float)
    factor = round(cfg.bin_s / settings['bin_size_s'])
    counts = counts.reshape(len(trials), len(units), -1, factor).sum(-1)
    rates = counts / cfg.bin_s
    normalized = (rates - baseline[..., None]) / scale[None, :, None]
    condition_rates = condition_curves(rates, trials)
    condition_normalized = condition_curves(normalized, trials)
    condition_predicted = condition_curves(predicted, trials)
    centered = condition_normalized - condition_normalized.mean(-1, keepdims=True)
    shapes = centered / np.maximum(centered.std(-1, keepdims=True), 1e-8)
    curves = dict(observed=outcome(condition_normalized), reconstructed=outcome(condition_predicted),
                  raw_hz=outcome(condition_rates), baseline_hz=outcome(condition_normalized) * scale[:, None],
                  shapes=outcome(shapes))
    np.testing.assert_allclose(curves['baseline_hz'], outcome(condition_curves(rates - baseline[..., None], trials)), atol=1e-10)
    time = settings['response_start_s'] + (np.arange(counts.shape[-1]) + .5) * cfg.bin_s
    inventory = pd.read_csv(source / 'recordings.csv').set_index('session')
    edges = np.linspace(float(cfg.offset_window[0]), float(cfg.offset_window[1]),
                        round((cfg.offset_window[1] - cfg.offset_window[0]) / cfg.bin_s) + 1)
    offset_counts = np.empty((len(trials), len(units), len(edges) - 1))
    with Recording(Path(inventory.loc[checkpoint['recording'], 'source_path'])) as recording:
        if recording.identity != inventory.loc[checkpoint['recording'], 'source_identity']:
            raise ValueError('Raw spike source differs from cached source identity.')
        origin = float(recording.info['origin_s'])
        intervals = recording.intervals('behavior') - origin
        lower = trials.offset_s.to_numpy() + edges[0]
        upper = trials.offset_s.to_numpy() + edges[-1]
        covered = np.zeros(len(trials), dtype=bool)
        for low, high in intervals:
            covered |= (lower >= low) & (upper <= high)
        if not covered.all():
            raise ValueError('Some offset windows lack full behavioral-recording coverage.')
        for column, row in enumerate(units.itertuples()):
            spikes = recording.spikes(int(row.source_unit_row)) - origin
            offset_counts[:, column] = np.diff(np.searchsorted(spikes, trials.offset_s.to_numpy()[:, None] + edges, side='left'), axis=1)
            if column < 3:
                onset_edges = settings['response_start_s'] + np.arange(counts.shape[-1] + 1) * cfg.bin_s
                raw = np.diff(np.searchsorted(spikes, trials.onset_s.to_numpy()[:8, None] + onset_edges, side='left'), axis=1)
                np.testing.assert_array_equal(raw, counts[:8, column])
    offset_normalized = (offset_counts / cfg.bin_s - baseline[..., None]) / scale[None, :, None]
    curves['offset_observed'] = outcome(condition_curves(offset_normalized, trials))
    offsets = (edges[:-1] + edges[1:]) / 2
    print(f'{selection.name}: {len(units)} labeled CP neurons; {len(trials)} trials; raw alignment verified.', flush=True)
    return dict(name=str(selection.name), units=units, trials=trials, time=time, offset_time=offsets,
                curves=curves, condition_rates=condition_rates, scale=scale)


def plot_group(ax, data, representation, bootstrap_indices, records):
    time = data['offset_time'] if representation == 'offset_observed' else data['time']
    values = data['curves'][representation]
    for label, color in COLORS.items():
        group = values[data['units'].label.eq(label).to_numpy()]
        mean = group.mean(0)
        samples = group[bootstrap_indices[label]].mean(1)
        low, high = np.quantile(samples, [.025, .975], axis=0)
        ax.plot(time, mean, color=color, lw=2, label=f'{label} (n={len(group)})')
        ax.fill_between(time, low, high, color=color, alpha=.15)
        records.extend(dict(session=data['name'], representation=representation, label=label,
            time_s=t, mean=m, lower=l, upper=h) for t, m, l, h in zip(time, mean, low, high))
    ax.axvline(0, color='#888', ls='--', lw=1)
    ax.axhline(0, color='#aaa', lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_xlim(time[0] - .05, time[-1] + .05)


def make_plots(data, bootstrap_indices, cfg, output):
    records = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, constrained_layout=True)
    for col, session in enumerate(data):
        for row, representation in enumerate(['observed', 'reconstructed']):
            plot_group(axes[row, col], session, representation, bootstrap_indices[col], records)
            axes[row, col].set_title(f'{session["name"]} · {representation.capitalize()}')
        axes[0, col].legend(frameon=False)
    fig.suptitle('CP · Reward − omission responses across sessions', fontsize=17)
    fig.supylabel('Side-balanced firing-rate difference / neuron scale')
    fig.supxlabel('Time from lick-bout onset (s) · Shading: pointwise 95% neuron-bootstrap intervals', fontsize=11)
    fig.savefig(output / 'observed_vs_reconstructed.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True, constrained_layout=True)
    for col, session in enumerate(data):
        for row, representation in enumerate(['observed', 'offset_observed']):
            plot_group(axes[row, col], session, representation, bootstrap_indices[col], records)
            axes[row, col].set_title(f'{session["name"]} · Bout {"onset" if row == 0 else "offset"}')
            axes[row, col].set_xlabel(f'Time from bout {"onset" if row == 0 else "offset"} (s)')
        axes[0, col].legend(frameon=False)
    fig.suptitle('CP · Observed reward − omission responses\nAlignment to measured bout onset and offset', fontsize=16)
    fig.supylabel('Side-balanced firing-rate difference / neuron scale')
    fig.supxlabel('100-ms bins · No smoothing · Shading: pointwise 95% neuron-bootstrap intervals', fontsize=10)
    fig.savefig(output / 'onset_offset_comparison.png', dpi=int(cfg.dpi))
    plt.close(fig)

    target = data[1]
    d1 = np.flatnonzero(target['units'].label.eq('D1'))
    d2_mean = target['curves']['observed'][target['units'].label.eq('D2')].mean(0)
    fig, axes = plt.subplots(2, len(d1), figsize=(13, 7), sharex=True, constrained_layout=True)
    for column, unit in enumerate(d1):
        time = target['time']
        condition = target['condition_rates'][unit]
        axes[0, column].plot(time, .5 * (condition[0] + condition[1]), color='#2878a1', label='Reward')
        axes[0, column].plot(time, .5 * (condition[2] + condition[3]), color='#d48a2d', label='Omission')
        axes[0, column].set_title(f'March 31 · Unit {int(target["units"].iloc[unit].id)} · D1')
        axes[0, column].set_ylabel('Observed firing rate (Hz)')
        axes[1, column].plot(time, target['curves']['observed'][unit], color='#333', lw=2, label='Observed')
        axes[1, column].plot(time, target['curves']['reconstructed'][unit], color='#2878a1', lw=2, label='Reconstructed')
        axes[1, column].plot(time, d2_mean, color=COLORS['D2'], ls='--', label='March 31 D2 mean')
        axes[1, column].set_ylabel('Reward − omission / neuron scale')
        for ax in axes[:, column]:
            ax.axvline(0, color='#999', ls='--', lw=.8)
            ax.axhline(0, color='#aaa', lw=.6)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(-.5, 3)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].legend(frameon=False, fontsize=9)
    fig.suptitle('The three March 31 D1 neurons · Equal weighting of left and right trials', fontsize=16)
    fig.supxlabel('Time from lick-bout onset (s) · 100-ms bins · No smoothing')
    fig.savefig(output / 'march31_individual_d1.png', dpi=int(cfg.dpi))
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    for ax, representation, title in zip(axes, ['observed', 'baseline_hz', 'raw_hz'],
        ['Normalized baseline-relative', 'Baseline-relative Hz', 'Absolute-rate difference (Hz)']):
        for i, session in enumerate(data):
            late = (session['time'] >= cfg.late_window[0]) & (session['time'] < cfg.late_window[1])
            scalar = session['curves'][representation][:, late].mean(1)
            for j, (label, color) in enumerate(COLORS.items()):
                selected = session['units'].label.eq(label).to_numpy()
                values = scalar[selected]
                positions = i * 3 + j + np.linspace(-.15, .15, len(values))
                ax.scatter(positions, values, c=color, alpha=.65, s=25)
                ax.plot([i * 3 + j - .23, i * 3 + j + .23], [values.mean()] * 2, c='black', lw=2)
        ax.set(xticks=[0, 1, 3, 4], xticklabels=['Dec D1', 'Dec D2', 'Mar D1', 'Mar D2'], title=title)
        ax.axhline(0, color='#999', lw=.8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Observed late reward − omission response · {cfg.late_window[0]:g}–{cfg.late_window[1]:g} s after onset', fontsize=15)
    fig.supxlabel('One dot = one neuron · Black lines = group means')
    fig.savefig(output / 'late_response_distribution.png', dpi=int(cfg.dpi))
    plt.close(fig)
    pd.DataFrame(records).drop_duplicates(['session', 'representation', 'label', 'time_s']).to_csv(output / 'group_curves.csv', index=False)


def summarize(data, bootstrap_indices, cfg, output):
    summaries, units, comparisons, behavior = [], [], [], []
    curve_correlations = []
    late_samples = {}
    for session, resamples in zip(data, bootstrap_indices):
        labels = session['units'].label.to_numpy()
        late = (session['time'] >= cfg.late_window[0]) & (session['time'] < cfg.late_window[1])
        for name, curves in session['curves'].items():
            if name == 'offset_observed':
                continue
            values = curves[:, late].mean(1)
            means = {}
            boot = {}
            for label in COLORS:
                group = values[labels == label]
                means[label] = group.mean()
                boot[label] = group[resamples[label]].mean(1)
                summaries.append(dict(session=session['name'], representation=name, label=label,
                    neurons=len(group), mean=group.mean(), median=np.median(group),
                    lower=np.quantile(boot[label], .025), upper=np.quantile(boot[label], .975)))
            difference = boot['D1'] - boot['D2']
            late_samples[(session['name'], name)] = difference
            comparisons.append(dict(session=session['name'], representation=name,
                d1_minus_d2=means['D1'] - means['D2'], lower=np.quantile(difference, .025), upper=np.quantile(difference, .975)))
            for row, value in zip(session['units'].itertuples(), values):
                units.append(dict(session=session['name'], unit_id=int(row.id), label=row.label, representation=name, late_outcome=value))
        for label in COLORS:
            mask = labels == label
            observed = session['curves']['observed'][mask]
            predicted = session['curves']['reconstructed'][mask]
            correlations = [np.corrcoef(a, b)[0, 1] if a.std() > 1e-10 and b.std() > 1e-10 else np.nan for a, b in zip(observed, predicted)]
            curve_correlations.extend(dict(session=session['name'], unit_id=int(unit_id), label=label,
                observed_reconstructed_r=correlation) for unit_id, correlation in
                zip(session['units'].loc[mask, 'id'], correlations))
            print(f'{session["name"]} {label}: median per-neuron observed/predicted outcome-curve r={np.nanmedian(correlations):.3f}', flush=True)
        for condition in CONDITIONS:
            duration = session['trials'].loc[session['trials'].condition.eq(condition), 'bout_duration_s']
            behavior.append(dict(session=session['name'], condition=condition, trials=len(duration),
                mean_bout_duration_s=duration.mean(), median_bout_duration_s=duration.median()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'late_group_summary.csv', index=False)
    pd.DataFrame(units).to_csv(output / 'late_neuron_responses.csv', index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(output / 'late_cell_type_differences.csv', index=False)
    pd.DataFrame(behavior).to_csv(output / 'bout_duration_summary.csv', index=False)
    pd.DataFrame(curve_correlations).to_csv(output / 'outcome_curve_correlations.csv', index=False)
    target = data[1]
    late = (target['time'] >= cfg.late_window[0]) & (target['time'] < cfg.late_window[1])
    values = target['curves']['observed'][:, late].mean(1)
    d1 = target['units'].label.eq('D1').to_numpy()
    observed = values[d1].mean() - values[~d1].mean()
    null = np.array([values[list(ids)].mean() - (values.sum() - values[list(ids)].sum()) / (len(values) - d1.sum())
                     for ids in combinations(range(len(values)), int(d1.sum()))])
    test = pd.DataFrame([dict(session=target['name'], measure='late_observed_normalized_D1_minus_D2',
        effect=observed, p_two_sided=float(np.mean(abs(null) >= abs(observed) - 1e-12)), assignments=len(null))])
    test.to_csv(output / 'march31_exact_late_test.csv', index=False)
    jackknife = []
    for index in np.flatnonzero(d1):
        keep = d1.copy()
        keep[index] = False
        jackknife.append(dict(omitted_d1_unit=int(target['units'].iloc[index].id),
            remaining_d1_mean=values[keep].mean(), d2_mean=values[~d1].mean(), difference=values[keep].mean() - values[~d1].mean()))
    pd.DataFrame(jackknife).to_csv(output / 'march31_d1_leave_one_out.csv', index=False)
    contrast = late_samples[(data[1]['name'], 'observed')] - late_samples[(data[0]['name'], 'observed')]
    print('Late observed group summaries:\n' + summary[summary.representation == 'observed'].to_string(index=False), flush=True)
    print('D1 minus D2 gaps:\n' + comparison[comparison.representation.isin(['observed', 'reconstructed', 'baseline_hz', 'raw_hz'])].to_string(index=False), flush=True)
    print('Target exact test:\n' + test.to_string(index=False), flush=True)
    print(f'Change in normalized D1–D2 gap: neuron-bootstrap 95% interval {np.quantile(contrast,[.025,.975])}', flush=True)


def run(cfg):
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    torch.set_num_threads(int(cfg.cpu_threads))
    data = [load_session(session, cfg) for session in cfg.sessions]
    rng = np.random.default_rng(int(cfg.seed))
    bootstrap_indices = []
    for session in data:
        bootstrap_indices.append({label: rng.integers(0, (session['units'].label == label).sum(),
            (int(cfg.bootstrap_samples), (session['units'].label == label).sum())) for label in COLORS})
    make_plots(data, bootstrap_indices, cfg, output)
    summarize(data, bootstrap_indices, cfg, output)
    print(f'Figures: {output.resolve()}', flush=True)
