"""Reproduce the cue PSTH with default QC and available drift estimates."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials, recording_path
from src.experiments.responses.population_psth import read_units, _plot_view


def response_shape_order(units, rates):
    """Correlation-distance ordering across all units, with constant curves last."""
    order = []
    rows = np.arange(len(units))
    curves = rates[rows]
    assert np.isfinite(curves).all()
    centered = curves - curves.mean(axis=1, keepdims=True)
    scale = centered.std(axis=1)
    valid = scale > np.finfo(float).eps * np.maximum(1, np.abs(curves).max(axis=1))
    active = rows[valid]
    if len(active) > 1:
        standardized = centered[valid] / scale[valid, None]
        distances = np.clip(pdist(standardized, metric='correlation'), 0, 2)
        assert np.isfinite(distances).all()
        tree = linkage(distances, method='average', optimal_ordering=True)
        active = active[leaves_list(tree)]
    order.extend(active)
    order.extend(rows[~valid])
    order = np.asarray(order, dtype=int)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(units)))
    return order


def run(cfg):
    out = resolve(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    with Recording(recording_path(cfg)) as recording:
        trials, info = audit_trials(recording, allow_no_opto=False)
        _, original = read_units(recording, cfg)
        regional = original.region.isin(list(cfg.regions))
        qc = original.default_qc.eq(True).fillna(False)
        finite = np.isfinite(original.drift_ptp.to_numpy(float))
        units = original.loc[regional & qc & finite].copy().reset_index(drop=True)
        units['plot_row'] = np.arange(len(units))
        assert len(units) and units.id.is_unique
        # Verify what the saved default-QC annotation means in this recording.
        expected_qc = (original.isi_violations_ratio.lt(.5)
                       & original.presence_ratio.gt(.8)
                       & original.amplitude_cutoff.lt(.1))
        assert np.array_equal(qc.to_numpy(), expected_qc.to_numpy())
        print(f'CP/ACB SUA+MUA: {regional.sum()}; default QC: {(regional & qc).sum()}; '
              f'finite drift_PTP: {len(units)}', flush=True)
        trials['window_start_s'] = trials.goCue_start_time - cfg.before_s
        trials['window_stop_s'] = trials.goCue_start_time + cfg.after_s
        trials['psth_included'] = (trials.usable.eq(True)
            & np.isfinite(trials.goCue_start_time)
            & trials.window_start_s.ge(trials.start_time)
            & trials.window_stop_s.le(trials.stop_time)
            & trials.window_start_s.ge(0)
            & trials.window_stop_s.le(float(info['opto_start_s'])))
        trials.to_csv(out / 'trial_inclusion.csv', index=False)
        selected = trials.loc[trials.psth_included].sort_values('goCue_start_time')
        assert len(selected) and selected.id.is_unique
        edges = np.linspace(-cfg.before_s, cfg.after_s,
                            round((cfg.before_s + cfg.after_s) / cfg.bin_size_s) + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        absolute_edges = (selected.goCue_start_time.to_numpy()[:, None]
                          + float(info['clock']['origin_s']) + edges)
        psth = np.empty((len(units), len(centers)))
        trial_counts = np.empty((len(units), len(selected), len(centers)), dtype=np.int32)
        for row, source_row in enumerate(units.source_unit_row):
            spikes = recording.spikes(int(source_row))
            assert np.isfinite(spikes).all() and np.all(np.diff(spikes) >= 0)
            counts = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
            trial_counts[row] = counts
            psth[row] = counts.mean(axis=0) / cfg.bin_size_s
        behavior = pd.DataFrame({'time_s': centers})
        lick_counts = np.zeros((len(selected), len(centers)), dtype=np.int32)
        for side in ['left', 'right']:
            licks = recording.events(f'{side}_lick')
            side_counts = np.diff(np.searchsorted(licks, absolute_edges, side='left'), axis=1)
            lick_counts += side_counts
            behavior[side] = side_counts.mean(0) / cfg.bin_size_s
        behavior['licks_hz'] = behavior.left + behavior.right
    baseline = psth[:, (centers >= cfg.baseline_s[0]) & (centers < cfg.baseline_s[1])].mean(1)
    mean = psth.mean(1)
    relative = np.divide(psth - baseline[:, None], mean[:, None],
                         out=np.full_like(psth, np.nan), where=mean[:, None] > 0)
    units['baseline_rate_hz'] = baseline
    units['display_window_mean_rate_hz'] = mean
    units.to_csv(out / 'units.csv', index=False)
    regions = units.groupby('region', sort=False).agg(
        n_units=('id', 'size'), first_row=('plot_row', 'min'), last_row=('plot_row', 'max'))
    limits = dict(rate_hz=float(np.quantile(psth, cfg.color_quantile)),
                  relative_change=float(np.nanquantile(np.abs(relative), cfg.color_quantile)))
    if cfg.get('split_conditions', False):
        conditions = []
        for choice, side, reward, outcome in [(0, 'Left', 1, 'Reward'), (1, 'Right', 1, 'Reward'),
                                               (0, 'Left', 0, 'Omission'), (1, 'Right', 0, 'Omission')]:
            mask = (selected.animal_response.eq(choice) & selected.rewarded.eq(reward)).to_numpy()
            if not mask.any():
                raise ValueError(f'No trials for {side} {outcome}')
            rates = trial_counts[:, mask].mean(axis=1) / cfg.bin_size_s
            # Keep the pooled baseline and denominator fixed so conditions are comparable.
            change = np.divide(rates - baseline[:, None], mean[:, None],
                               out=np.full_like(rates, np.nan), where=mean[:, None] > 0)
            licking = pd.DataFrame({'time_s': centers,
                'licks_hz': lick_counts[mask].mean(0) / cfg.bin_size_s})
            conditions.append((side, outcome, mask, rates, change, licking))
        limits = dict(rate_hz=float(np.quantile(np.stack([c[3] for c in conditions]), cfg.color_quantile)),
                      relative_change=float(np.nanquantile(np.abs(np.stack([c[4] for c in conditions])), cfg.color_quantile)))
        assert sum(c[2].sum() for c in conditions) == selected.animal_response.isin([0, 1]).sum()
        display_conditions = []
        for side, outcome, mask, rates, change, licking in conditions:
            label = f'{side} · {outcome}'
            print(f'{label}: {mask.sum()} trials', flush=True)
            display_units = units
            if cfg.get('row_order') == 'response_shape':
                order = response_shape_order(units, rates)
                display_units = units.iloc[order].copy().reset_index(drop=True)
                display_units['source_plot_row'] = display_units.plot_row
                display_units['plot_row'] = np.arange(len(units))
                display_units.to_csv(out / f'units_{side.lower()}_{outcome.lower()}.csv', index=False)
                rates, change = rates[order], change[order]
            display_conditions.append((label, int(mask.sum()), display_units, rates, change, licking))
            if not cfg.get('combine', False):
                _plot_view(cfg, out, display_units, regions, selected.loc[mask], edges, rates, change, licking, limits,
                           suffix=f'_{side.lower()}_{outcome.lower()}', show_depth_label=False,
                           shared_lick_trace=True, modes=('overview',), condition_title=label)
        if cfg.get('combine', False):
            plot_combined(cfg, out, display_conditions, edges, limits)
    else:
        _plot_view(cfg, out, units, regions, selected, edges, psth, relative, behavior, limits,
                   show_depth_label=False, shared_lick_trace=True, modes=('overview',))
    OmegaConf.save(cfg, out / 'config.yaml')
    print(regions.to_string())
    print('Sorting:', units.decoder_label.value_counts().to_dict())
    print('Trials:', len(selected), 'of', len(trials),
          '; no-response:', int(selected.animal_response.eq(2).sum()))
    print('Audit exclusions:', trials.loc[~trials.usable, 'exclusion_reason'].value_counts().to_dict())
    print('Additional window exclusions:', int((trials.usable & ~trials.psth_included).sum()))
    print(out, flush=True)


def plot_combined(cfg, out, conditions, edges, limits):
    """Four trial categories with shared scales and independent neuron orders."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba, Normalize
    from matplotlib.patches import Patch

    region_colors = {'CP': '#9467BD', 'ACB': '#8C564B'}
    tag_colors = {'D1': '#2563EB', 'D2': '#D97706', 'Unlabeled': '#D4D9E1'}
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig = plt.figure(figsize=(18, 14))
        grid = fig.add_gridspec(2, 2, left=.045, right=.985, bottom=.13, top=.88,
                               wspace=.11, hspace=.27)
        lick_max = max(c[5].licks_hz.max() for c in conditions) * 1.1
        for index, (label, count, units, rates, change, licking) in enumerate(conditions):
            row, column = divmod(index, 2)
            inner = grid[row, column].subgridspec(2, 4, height_ratios=[1, 6],
                         width_ratios=[.12, .12, 4, 4], wspace=.10, hspace=.36)
            top = fig.add_subplot(inner[0, 2:])
            top.plot(licking.time_s, licking.licks_hz, color='#475569', lw=1.3)
            top.axvline(0, color='#94A3B8', ls='--', lw=.8)
            top.set(xlim=(edges[0], edges[-1]), ylim=(0, lick_max), ylabel='Licks/s',
                    xticks=[-2, 0, 3], title=f'{label} · {count} trials')
            top.tick_params(axis='x', labelbottom=False)
            for strip_column, (field, palette, title) in enumerate([
                    ('region', region_colors, 'Region'), ('label', tag_colors, 'Tag')]):
                ax = fig.add_subplot(inner[1, strip_column])
                colors = np.array([to_rgba(palette[v]) for v in units[field]])[:, None, :]
                ax.imshow(colors, aspect='auto', interpolation='nearest')
                ax.set_title(title, rotation=90, fontsize=9, pad=6)
                ax.axis('off')
            for col, values, title, cmap, norm in [
                    (2, rates, 'Observed firing', 'magma', Normalize(0, limits['rate_hz'])),
                    (3, change, 'Within-neuron response', 'RdBu_r',
                     Normalize(-limits['relative_change'], limits['relative_change']))]:
                ax = fig.add_subplot(inner[1, col])
                im = ax.imshow(values, aspect='auto', interpolation='nearest', cmap=cmap, norm=norm,
                               extent=(edges[0], edges[-1], len(units), 0))
                ax.axvline(0, color='#B2BDCC', ls='--', lw=.8)
                ax.set(title=title, yticks=[], xticks=[-2, -1, 0, 1, 2, 3])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if col == 2:
                    rate_image = im
                else:
                    change_image = im
        fig.suptitle(f'December 10 · {len(conditions[0][2])} units · 50 ms bins', fontsize=18, y=.98)
        fig.text(.5, .95, 'default_qc = True · drift_PTP available · SUA + MUA', ha='center', fontsize=12)
        handles = [Patch(color=color, label=name) for name, color in {**region_colors, **tag_colors}.items()]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .94), ncol=5, frameon=False)
        fig.text(.5, .095, 'Time from go cue (s)', ha='center', fontsize=12)
        for image, rect, label in [
                (rate_image, [.10, .055, .36, .015], 'Firing rate (Hz)'),
                (change_image, [.57, .055, .36, .015], 'Δ firing / unit mean')]:
            fig.colorbar(image, cax=fig.add_axes(rect), orientation='horizontal', label=label)
        path = out / 'population_psth_choice_outcome_combined.png'
        fig.savefig(path, dpi=220, bbox_inches='tight')
        plt.close(fig)
        print(path, flush=True)
