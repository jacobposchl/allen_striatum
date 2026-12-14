"""Smoothed trial-mean PSTHs and across-trial SD for action-positive units."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.intervals import intersect
from src.data.io import resolve
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.tuning.value_outcome_learning import edges_for


def plot_psths(curves, units, cfg, fit_cfg, output):
    columns = 3
    rows = int(np.ceil(len(units)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(14, 4*rows), sharex=True,
                             sharey=True, squeeze=False, layout='constrained')
    positive = curves.loc[curves.rate_hz > 0, 'rate_hz']
    if positive.empty:
        raise ValueError('No positive firing rates to plot on a log axis')
    low, high = float(cfg.log_floor_hz), (curves.rate_hz+curves.sd_hz).max()*1.15
    colors = {0: '#357eaf', 1: '#d55b47'}
    for ax, unit in zip(axes.flat, units.itertuples()):
        subset = curves.loc[curves.global_unit_id.eq(unit.global_unit_id)]
        ax.axvspan(*fit_cfg.pre_window_s, color='#dce1e7', alpha=.5, zorder=0)
        for side, label in [(0, 'Left'), (1, 'Right')]:
            part = subset.loc[subset.choice.eq(side)]
            # Keep exact zeros in the saved data, but do not invent a positive log-floor.
            rate = part.rate_hz.to_numpy().copy()
            rate[rate <= 0] = np.nan
            sd = part.sd_hz.to_numpy()
            ax.fill_between(part.time_s.to_numpy(), np.maximum(rate-sd, low),
                            np.maximum(rate+sd, low), color=colors[side], alpha=.17,
                            linewidth=0)
            ax.plot(part.time_s, rate, color=colors[side], lw=1.6,
                    label=f'{label} (n={part.trials.iloc[0]})')
        ax.axvline(0, color='#555', linestyle='--', lw=1)
        ax.set_yscale('log')
        ax.set(xlim=tuple(cfg.window_s), ylim=(low, high), xticks=np.arange(-3, 4),
               title=f'Unit {int(unit.unit_id)} · {unit.region} · {unit.label} · {unit.sorting.upper()}\n{unit.session}')
        ticks = [x for x in [.01, .03, .1, .3, 1, 3, 10, 30, 100, 300, 1000] if low <= x <= high]
        ax.set_yticks(ticks, [f'{x:g}' for x in ticks])
        ax.minorticks_off()
        ax.legend(frameon=False, fontsize=9, loc='best')
        ax.grid(axis='y', alpha=.13)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel('Time from go cue (s)')
        ax.set_ylabel('Firing rate (Hz, log scale)')
        ax.tick_params(labelbottom=True)
    for ax in list(axes.flat)[len(units):]:
        ax.remove()
    fig.savefig(output/'action_neurons_go_cue_psths.png', dpi=200)
    plt.close(fig)


def run(cfg):
    analysis = resolve(cfg.analysis)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    filters = load_unit_filters(cfg.unit_filters)
    fit_cfg = OmegaConf.load(analysis/'config.yaml')
    if filters != fit_cfg.unit_filters:
        raise ValueError('Current unit filters differ from the fitted analysis')
    if fit_cfg.pre_anchor != 'go_cue' or float(cfg.bin_size_s) != float(fit_cfg.bin_size_s):
        raise ValueError('Expected the cue-aligned fit with matching bin duration')
    tests = pd.read_csv(analysis/'neuron_tests.csv')
    selected = tests.loc[tests.test.eq('pre_action') & tests.supported].sort_values(['recording', 'unit_id'])
    if selected.empty or selected.global_unit_id.duplicated().any():
        raise ValueError('Expected unique supported action units')
    edges = edges_for(cfg.window_s, float(cfg.bin_size_s))
    centers = (edges[:-1]+edges[1:])/2
    sigma_bins = float(cfg.smoothing_sigma_s)/float(cfg.bin_size_s)
    truncate = float(cfg.smoothing_truncate)
    if not np.isfinite([sigma_bins, truncate, cfg.log_floor_hz]).all() or min(sigma_bins, truncate, cfg.log_floor_hz) <= 0:
        raise ValueError('Smoothing parameters and log display floor must be positive and finite')
    padding = max(1, int(np.ceil(truncate*sigma_bins)))
    padded_edges = np.r_[edges[0]-np.arange(padding, 0, -1)*float(cfg.bin_size_s), edges,
                         edges[-1]+np.arange(1, padding+1)*float(cfg.bin_size_s)]
    curve_rows, unit_rows = [], []
    for name, examples in selected.groupby('recording', sort=False):
        folder = analysis/'cache'/name
        all_trials = pd.read_csv(folder/'trials.csv', float_precision='round_trip')
        analyzed = all_trials.loc[all_trials.neural_eligible].reset_index(drop=True)
        with Recording(resolve(fit_cfg.recording_root)/(name+'.h5')) as recording:
            origin = float(recording.info['origin_s'])
            bounds = intersect(recording.intervals('behavior'), recording.intervals('full'))
            bounds = intersect(bounds, recording._interval('spikes/domain'))-origin
            coverage = np.zeros(len(analyzed), dtype=bool)
            for low, high in bounds:
                coverage |= ((analyzed.goCue_start_time+padded_edges[0] >= low) &
                             (analyzed.goCue_start_time+padded_edges[-1] <= high))
            trials = analyzed.loc[coverage]
            if not trials.animal_response.isin([0, 1]).all():
                raise ValueError('Expected analyzed choice trials')
            units = recording.units
            eligible = unit_filter_mask(units, filters)
            with np.load(folder/'responses.npz') as fitted:
                np.testing.assert_array_equal(fitted['stored_trial_index'], analyzed.stored_trial_index)
                for example in examples.itertuples():
                    matching = units.loc[units.global_unit_id.eq(example.global_unit_id) & eligible]
                    if len(matching) != 1:
                        raise ValueError(f'Positive unit no longer eligible: {example.global_unit_id}')
                    unit = matching.iloc[0]
                    spikes = recording.spikes(int(unit.source_unit_row))-origin
                    padded_counts = np.diff(np.searchsorted(
                        spikes, trials.goCue_start_time.to_numpy()[:, None]+padded_edges, side='left'), axis=1)
                    counts = padded_counts[:, padding:-padding]
                    # Smooth each trial independently in linear Hz; then compute across-trial SD.
                    smoothed = gaussian_filter1d(padded_counts.astype(float)/float(cfg.bin_size_s),
                                                 sigma=sigma_bins, axis=1, truncate=truncate,
                                                 mode='constant')[:, padding:-padding]
                    fit_index = np.flatnonzero(fitted['unit_id'] == example.unit_id)[0]
                    inside = (centers > fit_cfg.pre_window_s[0]) & (centers < fit_cfg.pre_window_s[1])
                    np.testing.assert_array_equal(counts[:, inside], fitted['pre_counts'][coverage, fit_index])
                    for side in [0, 1]:
                        mask = trials.animal_response.eq(side).to_numpy()
                        if mask.sum() < 2:
                            raise ValueError('At least two trials per choice are needed for sample SD')
                        mean = smoothed[mask].mean(0)
                        sd = smoothed[mask].std(axis=0, ddof=1)
                        curve_rows.extend(dict(global_unit_id=example.global_unit_id, unit_id=int(example.unit_id),
                                               choice=side, trials=int(mask.sum()), time_s=time, rate_hz=rate,
                                               sd_hz=spread, lower_sd_hz=rate-spread, upper_sd_hz=rate+spread)
                                          for time, rate, spread in zip(centers, mean, sd))
                    unit_rows.append(dict(global_unit_id=example.global_unit_id, unit_id=int(example.unit_id),
                                          session=example.session, region=unit.ccf_acronym,
                                          label='Untagged' if unit.label == 'Unlabeled' else unit.label,
                                          sorting=unit.decoder_label, q_value=example.q_value, cv_gain=example.cv_gain,
                                          analyzed_trials=len(analyzed), plotted_trials=len(trials),
                                          left_trials=int(trials.animal_response.eq(0).sum()),
                                          right_trials=int(trials.animal_response.eq(1).sum())))
    curves, units = pd.DataFrame(curve_rows), pd.DataFrame(unit_rows)
    curves.to_csv(output/'psth_rates.csv', index=False)
    units.to_csv(output/'plotted_units.csv', index=False)
    OmegaConf.save(OmegaConf.merge(cfg, {'unit_filters': filters}), output/'config.yaml')
    plot_psths(curves, units, cfg, fit_cfg, output)
    print(units[['unit_id', 'session', 'label', 'left_trials', 'right_trials', 'analyzed_trials', 'plotted_trials']].to_string(index=False))
    print(f'Zero-rate bins: {int(curves.rate_hz.eq(0).sum())}/{len(curves)}; '
          'PSTH bins in the tested interval match fitted counts exactly.')
    print(f'Lower SD bounds below log floor: {int(curves.lower_sd_hz.lt(cfg.log_floor_hz).sum())}/{len(curves)}; '
          f'Gaussian sigma {float(cfg.smoothing_sigma_s)*1000:g} ms; SD computed across smoothed trials.')
