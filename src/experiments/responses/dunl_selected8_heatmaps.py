"""Identical-scale raw and reconstructed heatmaps from the final model's test cache."""
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_interleaved_search import fingerprint


def run(cfg):
    require_compute()
    source, output = resolve(cfg.source), resolve(cfg.output)
    fitted = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(fitted.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Selected model uses different unit eligibility filters')
    original = OmegaConf.load(resolve(fitted.visualization.source)/'config.yaml')
    search_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(original).items() if k != 'resolved'})
    if fingerprint(search_cfg, original.resolved.source_config) != fitted.resolved.fingerprint:
        raise ValueError('Original data or model code changed since the reconstruction cache was produced')
    units = pd.read_csv(source/'units.csv').set_index('unit_index')
    requested = list(cfg.examples)
    if len(set(requested)) != len(requested) or not set(requested) <= set(units.index):
        raise ValueError('Examples must be unique neuron indices in the fitted cohort')
    examples = units.loc[requested].reset_index()
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    with np.load(resolve(cfg.reconstructions)) as cached:
        if str(cached['model_sha256']) != model_hash:
            raise ValueError('Cached reconstructions belong to a different model')
        times = cached['times']
        selected = np.isin(cached['unit_index'], requested)
        meta = pd.DataFrame(dict(cache_row=np.flatnonzero(selected),
            unit_index=cached['unit_index'][selected], source_trial_row=cached['source_trial_row'][selected]))
        # This cache stores Hz already, unlike the historical expected-count cache.
        reconstructed = cached['rates'][selected]
    meta['array_row'] = np.arange(len(meta))
    meta = meta.merge(examples[['unit_index', 'recording_file']], on='unit_index', validate='many_to_one')
    splits = pd.read_csv(source/'trial_splits.csv')
    meta = meta.merge(splits[['recording_file', 'source_trial_row', 'go_cue_s', 'split']],
        on=['recording_file', 'source_trial_row'], validate='many_to_one')
    if not meta.split.eq('test').all() or meta.duplicated(['unit_index', 'source_trial_row']).any():
        raise ValueError('Example cache must contain unique held-out trials only')
    meta = meta.sort_values(['unit_index', 'go_cue_s']).reset_index(drop=True)
    dt = float(fitted.resolved.source_config.bin_size_s)
    np.testing.assert_allclose(np.diff(times), dt)
    edges = np.r_[times-dt/2, times[-1]+dt/2]
    np.testing.assert_allclose(edges[[0, -1]], fitted.resolved.source_config.window_s)
    raw = np.empty((len(meta), len(times)), dtype=float)
    reconstructed = reconstructed[meta.array_row.to_numpy()]
    root = resolve(fitted.resolved.source_config.recording_root)
    for recording_file, group in examples.groupby('recording_file'):
        with Recording(root/(recording_file+'.h5')) as recording:
            _, eligible = selected_units(recording, unit_filters=cfg.unit_filters)
            for neuron in group.itertuples():
                if neuron.global_unit_id not in set(eligible.global_unit_id):
                    raise ValueError(f'Example {neuron.unit_index} no longer passes shared filters')
                rows = np.flatnonzero(meta.unit_index.eq(neuron.unit_index))
                spikes = recording.spikes(int(neuron.source_unit_row))
                absolute = meta.go_cue_s.to_numpy()[rows, None]+edges
                counts = np.diff(np.searchsorted(spikes, absolute, side='left'), axis=1)
                np.testing.assert_array_equal(counts.sum(axis=1), np.diff(
                    np.searchsorted(spikes, absolute[:, [0, -1]], side='left'), axis=1).ravel())
                raw[rows] = counts/dt
    if not np.isfinite(reconstructed).all() or np.any(reconstructed < 0):
        raise ValueError('Expected finite nonnegative reconstructed firing rates')
    meta['display_trial'] = meta.groupby('unit_index').cumcount()+1
    meta['raw_mean_hz'] = raw.mean(axis=1)
    meta['reconstructed_mean_hz'] = reconstructed.mean(axis=1)
    output.mkdir(parents=True, exist_ok=True)
    meta.drop(columns='array_row').to_csv(output/'displayed_trials.csv', index=False)
    examples[['unit_index', 'global_unit_id', 'recording_file', 'animal', 'label', 'ccf_acronym']].to_csv(
        output/'example_neurons.csv', index=False)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    summaries = []
    for region, group in examples.groupby('ccf_acronym', sort=False):
        fig, axes = plt.subplots(len(group), 2, figsize=(11, 3.1*len(group)), squeeze=False,
                                  sharex=True, layout='constrained')
        for row, neuron in enumerate(group.itertuples()):
            take = meta.unit_index.eq(neuron.unit_index).to_numpy()
            observed, predicted = raw[take], reconstructed[take]
            vmax = max(1., float(np.percentile(np.r_[observed.ravel(), predicted.ravel()], cfg.color_percentile)))
            n = len(observed)
            summaries.append(dict(unit_index=neuron.unit_index, region=region, label=neuron.label,
                test_trials=n, color_max_hz=vmax, raw_mean_hz=float(observed.mean()),
                reconstructed_mean_hz=float(predicted.mean()),
                raw_saturated_fraction=float((observed > vmax).mean()),
                reconstructed_saturated_fraction=float((predicted > vmax).mean())))
            for column, (values, name) in enumerate([(observed, 'Raw'), (predicted, 'DUNL reconstruction')]):
                ax = axes[row, column]
                im = ax.imshow(values, origin='upper', aspect='auto', interpolation='nearest', cmap='magma',
                    vmin=0, vmax=vmax, extent=[edges[0], edges[-1], n+.5, .5])
                ax.axvline(0, color='white', lw=.7, ls=':')
                label = neuron.label.replace('Unlabeled', 'Untagged')
                ax.set_title(f'#{neuron.unit_index} · {label} · {region} — {name}', fontsize=10)
                ax.set(xticks=np.arange(0, 6))
                if column == 0:
                    ax.set(yticks=[1, *range(20, n+1, 20)], ylabel='Test trial (chronological)')
                else:
                    ax.set_yticks([])
                if row == len(group)-1:
                    ax.set_xlabel('Time from go cue (s)')
            bar = fig.colorbar(im, ax=axes[row, :], pad=.015, shrink=.9, label='Hz', extend='max')
            bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        path = output/f'{region.lower()}_raw_vs_dunl_50ms.png'
        fig.savefig(path, dpi=190, bbox_inches='tight', pad_inches=.08)
        plt.close(fig)
        print(f'Saved {path}', flush=True)
    pd.DataFrame(summaries).to_csv(output/'heatmap_summary.csv', index=False)
    cfg.resolved = dict(model_sha256=model_hash, source_fingerprint=fitted.resolved.fingerprint,
        model=OmegaConf.to_container(fitted.resolved.selected), bin_size_s=dt, window_s=edges[[0, -1]].tolist(),
        selection='Same six neuron IDs as the previous raw/reconstruction examples; no selection on new fit quality',
        trials='All original interleaved test trials per example, ordered chronologically; zero-spike trials retained',
        raw='Unsmooth spike counts divided by the native 50-ms bin duration',
        reconstruction='Frozen eight-kernel fit; all bins observed during inference on held-out trials; cache already in Hz',
        color_scale='Shared linear Hz scale within each neuron pair; pooled 99.5th percentile; saturation recorded in heatmap_summary.csv')
    OmegaConf.save(cfg, output/'config.yaml')
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
