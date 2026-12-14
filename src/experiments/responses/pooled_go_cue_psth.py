"""Conditioned cue PSTHs with a single anatomical row order across sessions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.session_go_cue_psth import cue_trial_windows, cue_psth


CONDITIONS = [('reward', 'ipsilateral'), ('reward', 'contralateral'),
              ('omission', 'ipsilateral'), ('omission', 'contralateral')]


def condition_masks(trials, hemisphere):
    choice = trials.animal_response.to_numpy()
    ignore = choice == 2
    rewarded = (trials.rewarded_historyL.eq(1) | trials.rewarded_historyR.eq(1)).to_numpy()
    known_reward = (trials.rewarded_historyL.isin([0, 1]) & trials.rewarded_historyR.isin([0, 1])).to_numpy()
    if not np.isin(choice, [0, 1, 2]).all() or not known_reward[~ignore].all():
        raise ValueError('Unclassified trial choice/outcome')
    if hemisphere not in ['Left', 'Right']:
        raise ValueError('Known hemisphere required for laterality')
    ipsi = 0 if hemisphere == 'Left' else 1
    masks = []
    for outcome, side in CONDITIONS:
        same_side = choice == (ipsi if side == 'ipsilateral' else 1-ipsi)
        mask = same_side & rewarded if outcome == 'reward' else (same_side & ~rewarded) | ignore
        masks.append(mask)
    # Responding trials enter once; ignore trials enter both omission panels.
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.where(ignore, 2, 1))
    return masks, ignore


def draw(units, rates, edges, limits, path, baseline_relative=False):
    plt.rcParams.update({'font.size': 12})
    annotations = [
        ('Region', 'ccf_acronym', {'CP': '#9467bd', 'ACB': '#8c564b'}),
        ('Cell type', 'label', {'D1': '#d17b31', 'D2': '#347eb8'}),
    ]
    annotation_colors = []
    for _, field, colors in annotations:
        if not units[field].isin(colors).all():
            raise ValueError(f'Unknown annotation labels in {field}')
        annotation_colors.append(np.array([to_rgba(colors[value]) for value in units[field]])[:, None])
    fig = plt.figure(figsize=(14, 13))
    grid = fig.add_gridspec(2, 4, width_ratios=[.28, 5, 5, .23],
                           left=.10, right=.92, bottom=.07, top=.87,
                           wspace=.13, hspace=.10)
    axes = np.empty((2, 2), dtype=object)
    for row in range(2):
        for col in range(2):
            shared = axes[0, 0] if row or col else None
            axes[row, col] = fig.add_subplot(grid[row, col+1], sharex=shared, sharey=shared)
        strip_grid = grid[row, 0].subgridspec(1, 2, wspace=.15)
        for col, (title, _, _) in enumerate(annotations):
            strip = fig.add_subplot(strip_grid[0, col], sharey=axes[0, 0])
            strip.imshow(annotation_colors[col], origin='upper', aspect='auto',
                         interpolation='nearest', extent=[0, 1, len(units)+.5, .5])
            strip.set(xticks=[], yticks=[1, len(units)], yticklabels=['Dorsal', 'Ventral'])
            strip.tick_params(axis='y', length=0, labelleft=col == 0)
            strip.spines[['top', 'right', 'bottom', 'left']].set_visible(False)
            if row == 0:
                strip.set_title(title, fontsize=10, rotation=90, pad=8)
            if col == 0:
                strip.set_ylabel('Reward' if row == 0 else 'Omission + ignore',
                                 fontsize=13, labelpad=12)
    if baseline_relative:
        if not limits[0] < 0 < limits[1]:
            raise ValueError('Baseline-relative color limits must span zero')
        # Keep a linear Hz mapping while positioning neutral white at zero.
        zero_position = -limits[0]/(limits[1]-limits[0])
        cmap = LinearSegmentedColormap.from_list('baseline_change',
                    [(0, '#2166ac'), (zero_position, '#f7f7f7'), (1, '#b2182b')], N=512)
    else:
        cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#cfcfcf')
    finite = rates[np.isfinite(rates)]
    below, above = (finite < limits[0]).any(), (finite > limits[1]).any()
    extend = 'both' if below and above else 'min' if below else 'max' if above else 'neither'
    for index, ax in enumerate(axes.flat):
        im = ax.imshow(np.ma.masked_invalid(rates[index]), origin='upper', aspect='auto',
                       interpolation='nearest', extent=[edges[0], edges[-1], len(units)+.5, .5],
                       cmap=cmap, norm=Normalize(vmin=limits[0], vmax=limits[1]))
        ax.axvline(0, color='#555555' if baseline_relative else 'white', ls='--', lw=.9)
        ax.set(yticks=[1, len(units)], yticklabels=['Dorsal', 'Ventral'],
               ylim=(len(units)+.5, .5),
               xticks=np.unique(np.r_[edges[0], np.arange(np.ceil(edges[0]), np.floor(edges[-1])+1)]))
        ax.tick_params(axis='y', length=0, labelleft=False)
        ax.tick_params(axis='x', labelbottom=index >= 2)
        if index < 2:
            ax.set_title(['Ipsilateral', 'Contralateral'][index], fontsize=16, pad=10)
        else:
            ax.set_xlabel('Time from go cue (s)')
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[:, 3]), extend=extend)
    bar.set_label('Δ firing rate from baseline (Hz)' if baseline_relative else 'Firing rate (Hz)')
    if np.isnan(rates).any():
        axes[0, 1].legend(handles=[Patch(color='#cfcfcf', label='No trials')],
                          loc='lower right', framealpha=.85, fontsize=9)
    title = 'Baseline-relative go-cue PSTHs' if baseline_relative else 'Go-cue PSTHs'
    fig.suptitle(f'{title} · {len(units)} units · ordered dorsal to ventral', fontsize=18, y=.99)
    for x, (title, _, colors) in zip([.39, .68], annotations):
        fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in colors.items()],
                   title='Anatomical region' if title == 'Region' else title,
                   loc='upper center', bbox_to_anchor=(x, .955), ncol=2, frameon=False)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run(cfg):
    cfg = OmegaConf.merge(cfg, {'unit_filters': load_unit_filters(cfg.get('unit_filters'))})
    if cfg.ignore_policy != 'include_in_both_omission_panels':
        raise ValueError('Unsupported ignore-trial policy')
    low, high = map(float, cfg.window_s)
    bins = round((high-low)/float(cfg.bin_size_s))
    if bins <= 0 or not np.isclose(bins*cfg.bin_size_s, high-low):
        raise ValueError('Window must contain a positive integer number of bins')
    edges = np.linspace(low, high, bins+1)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    unit_parts, rate_parts, support_parts = [], [], []
    for path in sorted(resolve(cfg.recording_root).glob('*.h5')):
        with Recording(path) as recording:
            _, units = selected_units(recording, regions=cfg.regions, unit_filters=cfg.unit_filters)
            units = units.loc[units.label.isin(cfg.labels)].copy().reset_index(drop=True)
            if units.empty:
                continue
            if (not np.isfinite(units[['ccf_dv', 'ccf_ml']].to_numpy(float)).all()
                    or units.ccf_ml.eq(cfg.ccf_ml_midline_um).any()):
                raise ValueError('Anatomy missing or ambiguous for a selected unit')
            units['hemisphere'] = np.where(units.ccf_ml < cfg.ccf_ml_midline_um, 'Left', 'Right')
            units['recording_file'] = path.stem
            trials, absolute_edges = cue_trial_windows(recording, edges)
            rates = np.full((4, len(units), bins), np.nan)
            supports = np.zeros((4, len(units), 3), dtype=int)
            for hemisphere, group in units.groupby('hemisphere'):
                masks, ignore = condition_masks(trials, hemisphere)
                for index, mask in enumerate(masks):
                    supports[index, group.index, :] = [mask.sum(), (mask & ~ignore).sum(), (mask & ignore).sum()]
                for index, unit in group.iterrows():
                    spikes = recording.spikes(int(unit.source_unit_row))
                    if not np.isfinite(spikes).all() or (np.diff(spikes) < 0).any():
                        raise ValueError('Invalid spike times')
                    for condition, mask in enumerate(masks):
                        if mask.any():
                            rates[condition, index] = cue_psth(spikes, absolute_edges[mask], float(cfg.bin_size_s))
            unit_parts.append(units)
            rate_parts.append(rates)
            support_parts.append(supports)
            print(f'{path.stem}: {len(units)} units, {len(trials)} cue windows', flush=True)
    units = pd.concat(unit_parts, ignore_index=True)
    if units.global_unit_id.duplicated().any():
        raise ValueError('Duplicate units')
    order = units.sort_values(['ccf_dv', 'global_unit_id'], kind='stable').index.to_numpy()
    units = units.loc[order].reset_index(drop=True)
    units['plot_row'] = np.arange(len(units))+1
    rates = np.concatenate(rate_parts, axis=1)[:, order]
    supports = np.concatenate(support_parts, axis=1)[:, order]
    percentiles = list(map(float, cfg.color_percentiles))
    if len(percentiles) != 2 or not 0 <= percentiles[0] < percentiles[1] <= 100:
        raise ValueError('Color percentiles must be increasing and between 0 and 100')
    limits = np.percentile(rates[np.isfinite(rates)], percentiles).tolist()
    if not 0 <= limits[0] < limits[1]:
        raise ValueError('Color limits must be nonnegative and increasing')
    positive = rates[np.isfinite(rates) & (rates > 0)]
    draw(units, rates, edges, limits, output/'pooled_go_cue_psth.png')
    fields = ['global_unit_id', 'recording_file', 'id', 'plot_row', 'ccf_dv', 'ccf_ml',
              'ccf_acronym', 'label', 'decoder_label', 'hemisphere', 'default_qc_behavior', 'drift_ptp']
    units[fields].to_csv(output/'units.csv', index=False)
    tables = []
    centers = (edges[:-1]+edges[1:])/2
    for index, (outcome, side) in enumerate(CONDITIONS):
        table = units[['global_unit_id', 'plot_row']].copy()
        table['outcome'] = outcome
        table['choice_side'] = side
        table[['trials', 'responded_trials', 'ignore_trials']] = supports[index]
        tables.append(pd.concat([table, pd.DataFrame(rates[index],
                          columns=[f'{time:+.3f}s_hz' for time in centers])], axis=1))
    pd.concat(tables, ignore_index=True).to_csv(output/'condition_psth_hz.csv', index=False)
    cfg['resolved_color_limits_hz'] = limits
    OmegaConf.save(cfg, output/'config.yaml')
    print(f'Shared linear color range: {limits[0]:.4g}–{limits[1]:.4g} Hz (percentiles {percentiles}).')
    print(f'{len(units)} units; DV {units.ccf_dv.min():g}–{units.ccf_dv.max():g} µm; '
          f'positive rates {positive.min():.3g}–{positive.max():.3g} Hz; '
          f'{int((supports[:, :, 0] == 0).sum())} unit/condition pairs without trials.')
