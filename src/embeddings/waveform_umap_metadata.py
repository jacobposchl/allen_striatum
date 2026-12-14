"""CCF position and choice-related firing rates on an existing waveform UMAP."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.intervals import intersect
from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import read_trials, match_choice_licks
from src.data.unit_filters import load_unit_filters
from src.embeddings.waveform_umap import collect_units
from src.experiments.tuning.cell_type_firing_distributions import interval_counts, window_coverage


def collect_metadata(data, cfg):
    window = np.asarray(cfg.metadata.choice_window_s, dtype=float)
    if window.shape != (2,) or not np.isfinite(window).all() or window[1] <= window[0]:
        raise ValueError('Choice window must contain finite, increasing endpoints')
    rows, audits = [], []
    for name, selected in data.groupby('recording', sort=True):
        with Recording(resolve(cfg.recording_root) / (name + '.h5')) as recording:
            units = recording.units.set_index('global_unit_id').loc[selected.global_unit_id]
            exposure = intersect(recording.intervals(cfg.metadata.session_domain),
                                 recording._interval('spikes/domain'))
            seconds = float(np.diff(exposure, axis=1).sum())
            if seconds <= 0:
                raise ValueError(f'No session exposure in {name}')
            origin = float(recording.info['origin_s'])
            trials = read_trials(recording, origin)
            trials, _, _ = match_choice_licks(
                trials, [recording.events(side + '_lick') - origin for side in ['left', 'right']])
            windows = trials.choice_time.to_numpy()[:, None] + window + origin
            matched = trials.choice_lick_status.eq('matched').to_numpy()
            keep = matched & window_coverage(windows, exposure)
            choice_count = int(keep.sum())
            if not choice_count:
                raise ValueError(f'No complete choice windows in {name}')
            choice_seconds = choice_count * float(window[1] - window[0])
            windows = windows[keep]
            for identity, unit in units.iterrows():
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                    raise ValueError(f'Invalid spike times for {identity}')
                session_spikes = int(interval_counts(spikes, exposure).sum())
                choice_spikes = int(interval_counts(spikes, windows).sum())
                mean_hz = session_spikes / seconds
                choice_hz = choice_spikes / choice_seconds
                rows.append(dict(global_unit_id=identity, ccf_dv=unit.ccf_dv,
                                 ccf_ml=unit.ccf_ml, ccf_ap=unit.ccf_ap,
                                 session_spikes=session_spikes, session_seconds=seconds,
                                 session_mean_hz=mean_hz, choice_trials=choice_count,
                                 choice_spikes=choice_spikes, choice_seconds=choice_seconds,
                                 choice_mean_hz=choice_hz,
                                 choice_minus_session_hz=choice_hz - mean_hz))
            audits.append(dict(recording=name, source_identity=recording.identity,
                               units=len(units), session_seconds=seconds,
                               responding_trials=int(trials.animal_response.isin([0, 1]).sum()),
                               matched_choices=int(matched.sum()), choice_windows=choice_count,
                               incomplete_windows=int((matched & ~keep).sum()),
                               left_choices=int((keep & trials.animal_response.eq(0)).sum()),
                               right_choices=int((keep & trials.animal_response.eq(1)).sum()),
                               rewarded_choices=int((keep & trials.rewarded.eq(1)).sum()),
                               unrewarded_choices=int((keep & trials.rewarded.eq(0)).sum())))
        print(f'{name}: {len(units)} units, {choice_count} choice windows', flush=True)
    columns = ['global_unit_id', 'recording', 'animal', 'session', 'region', 'label',
               'decoder_label', 'umap_1', 'umap_2']
    result = data[columns].merge(pd.DataFrame(rows), on='global_unit_id', how='left', validate='one_to_one')
    return result, pd.DataFrame(audits)


def draw_metadata(data, cfg, path):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(cfg.metadata.figure_width, cfg.metadata.figure_height))
    positions = [(.035, .54), (.365, .54), (.695, .54), (.20, .08), (.53, .08)]
    panels = [('ccf_dv', 'CCF DV', 'Ventral coordinate (mm)', 'viridis', .001),
              ('ccf_ml', 'CCF ML', 'Rightward coordinate (mm)', 'viridis', .001),
              ('ccf_ap', 'CCF AP', 'Posterior coordinate (mm)', 'viridis', .001),
              ('session_mean_hz', 'Session mean firing rate', 'Mean firing rate (Hz · log scale)', 'magma', 1),
              ('choice_minus_session_hz', 'Post-choice − session mean', 'FR difference (Hz · symmetric log)', 'RdBu_r', 1)]
    shuffled = data.iloc[np.random.default_rng(cfg.umap.random_state).permutation(len(data))]
    coordinates = data[['umap_1', 'umap_2']].to_numpy()
    lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
    padding = np.maximum((upper - lower) * .06, .1)
    for (left, bottom), (field, title, label, cmap, scale) in zip(positions, panels):
        ax = fig.add_axes([left, bottom, .245, .36])
        values = shuffled[field].to_numpy(float) * scale
        finite = np.isfinite(values)
        if not finite.any():
            raise ValueError(f'No finite values for {field}')
        if field == 'choice_minus_session_hz':
            limit = max(float(np.abs(values[finite]).max()), 1e-9)
            norm = SymLogNorm(linthresh=float(cfg.metadata.difference_linthresh_hz),
                              vmin=-limit, vmax=limit, base=10)
        elif field == 'session_mean_hz':
            if (values[finite] <= 0).any():
                raise ValueError('Log firing-rate colors require strictly positive session means')
            norm = LogNorm(values[finite].min(), values[finite].max())
        else:
            norm = Normalize(values[finite].min(), values[finite].max())
        if (~finite).any():
            missing = shuffled.loc[~finite]
            ax.scatter(missing.umap_1, missing.umap_2, c='#bdbdbd', s=19, linewidths=0,
                       label=f'Missing (n = {len(missing)})')
            ax.legend(frameon=False, fontsize=9)
        present = shuffled.loc[finite]
        points = ax.scatter(present.umap_1, present.umap_2, c=values[finite],
                            cmap=cmap, norm=norm, s=21, linewidths=0)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[],
               xlim=(lower[0] - padding[0], upper[0] + padding[0]),
               ylim=(lower[1] - padding[1], upper[1] + padding[1]))
        ax.set_aspect('equal', adjustable='box')
        ax.spines[['left', 'bottom']].set_color('#aeb5bd')
        ax.apply_aspect()
        bounds = ax.get_position()
        bar_ax = fig.add_axes([bounds.x1 + .008, bounds.y0, .009, bounds.height])
        bar = fig.colorbar(points, cax=bar_ax)
        if field in {'session_mean_hz', 'choice_minus_session_hz'}:
            magnitudes = np.array([1, 2, 5] if field == 'session_mean_hz' else [1, 3])
            decades = np.arange(-3, 4, dtype=float)
            ticks = (magnitudes[:, None] * 10 ** decades).ravel()
            if field == 'choice_minus_session_hz':
                ticks = np.r_[-ticks, 0, ticks]
                ticks = ticks[(np.abs(ticks) >= cfg.metadata.difference_linthresh_hz) | (ticks == 0)]
            ticks = np.sort(ticks[(ticks >= norm.vmin) & (ticks <= norm.vmax)])
            bar.set_ticks(ticks, labels=[f'{value:g}' for value in ticks])
            bar.minorticks_off()
        bar.set_label(label)
        bar.ax.tick_params(labelsize=9)
    fig.suptitle(f'Six-feature waveform UMAP · {len(data):,} CP/ACB units', fontsize=18)
    fig.savefig(path, dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)


def run(cfg):
    require_compute()
    output = resolve(cfg.output)
    saved_cfg = OmegaConf.load(output / 'config.yaml')
    filters = load_unit_filters(cfg.get('unit_filters'))
    if OmegaConf.to_container(filters) != OmegaConf.to_container(saved_cfg.unit_filters):
        raise ValueError('Saved UMAP uses different filters; refit before adding metadata')
    source = OmegaConf.load(resolve(cfg.feature_config))
    for key, value in [('regions', cfg.regions), ('features', cfg.features),
                       ('feature_sources', source.feature_sources)]:
        if OmegaConf.to_container(saved_cfg[key]) != OmegaConf.to_container(value):
            raise ValueError(f'Saved UMAP uses different {key}; refit before adding metadata')
    cfg = OmegaConf.merge(saved_cfg, {'metadata': cfg.metadata, 'recording_root': cfg.recording_root,
                                     'output': cfg.output, 'unit_filters': filters})
    data = pd.read_csv(output / 'neuron_waveform_umap.csv', float_precision='round_trip')
    previous_audit = pd.read_csv(output / 'selection_audit.csv')
    current, audit = collect_units(cfg)
    current = current.loc[current.all_features_finite].set_index('global_unit_id')
    if data.global_unit_id.duplicated().any() or set(current.index) != set(data.global_unit_id):
        raise ValueError('Eligible neuron identities changed; refit before adding metadata')
    pd.testing.assert_series_equal(audit.set_index('recording').source_identity.sort_index(),
                                   previous_audit.set_index('recording').source_identity.sort_index())
    np.testing.assert_array_equal(current.loc[data.global_unit_id, list(cfg.features)].to_numpy(),
                                  data[list(cfg.features)].to_numpy())
    if not np.isfinite(data[['umap_1', 'umap_2']].to_numpy()).all():
        raise ValueError('Saved UMAP contains nonfinite coordinates')
    annotated, support = collect_metadata(data, cfg)
    cfg.metadata['choice_alignment'] = 'matched recorded-side lick at registered response'
    cfg.metadata['choice_selection'] = 'all matched choices with complete windows in session exposure'
    cfg.metadata['session_exposure'] = 'session domain intersected with observed spike domain'
    cfg.metadata['rate_difference'] = 'mean per-choice window Hz minus session mean Hz'
    cfg.metadata['color_scales'] = 'CCF linear; mean FR log; FR difference symmetric log; full ranges'
    annotated.to_csv(output / 'neuron_waveform_umap_metadata.csv', index=False)
    support.to_csv(output / 'metadata_session_support.csv', index=False)
    OmegaConf.save(cfg, output / 'metadata_config.yaml')
    draw_metadata(annotated, cfg, output / 'waveform_umap_metadata.png')
    fields = ['ccf_dv', 'ccf_ml', 'ccf_ap', 'session_mean_hz', 'choice_minus_session_hz']
    print(annotated[fields].agg(['count', 'min', 'median', 'max']).to_string(), flush=True)
    print(f'Saved {output / "waveform_umap_metadata.png"}', flush=True)
