"""Firing rates and recorded CP/ACB composition for the existing pooled trial map."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.common.analysis import sha256
from src.data.io import require_compute
from src.data.recording import Recording, resolve_recording
from src.data.task import selected_units
from src.experiments.forecasting.cue_trial import cue_counts


def plot_results(table, sessions, output, seed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = table.iloc[np.random.default_rng(seed).permutation(len(table))]
    fig, axis = plt.subplots(figsize=(10, 7.5))
    fig.subplots_adjust(left=.07, right=.88, top=.85, bottom=.14)
    scatter = axis.scatter(points.umap_1, points.umap_2, c=points.population_rate_hz,
                           cmap='viridis', vmin=table.population_rate_hz.min(), vmax=table.population_rate_hz.max(),
                           s=22, alpha=.95, edgecolors='white', linewidths=.15)
    axis.set(xlabel='UMAP 1', ylabel='UMAP 2', aspect='equal', xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_visible(False)
    fig.colorbar(scatter, ax=axis, shrink=.8, label='Mean firing rate across selected units (Hz/unit)')
    fig.suptitle('Pooled trial UMAP · firing rate', fontsize=19, y=.96)
    fig.text(.5, .035, f'{len(table):,} trial points · exact existing coordinates\n'
             'Spikes in [cue − 1 s, cue + 1 s) ÷ 2 s ÷ number of selected CP/ACB units.\n'
             'Includes single units, multi-units, and units silent in the window; linear color scale, no clipping.',
             ha='center', fontsize=10, color='#454b52', linespacing=1.5)
    fig.savefig(output / 'pooled_cue_trial_umap_firing_rate.png', dpi=200, facecolor='white')
    plt.close(fig)

    dates = [pd.Timestamp(value[:10]).strftime('%b %d') for value in sessions.session]
    tick_labels = [f'{date}\n{group.replace("_map_group", " group")}'
                   for date, group in zip(dates, sessions.dominant_map_group)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    x = np.arange(len(sessions))
    axes[0].bar(x, sessions.cp_fraction, color='#397fb1', label='CP')
    axes[0].bar(x, sessions.acb_fraction, bottom=sessions.cp_fraction, color='#de9347', label='ACB')
    for i, row in enumerate(sessions.itertuples()):
        axes[0].text(i, row.cp_fraction / 2, f'{row.cp_units} CP\n{row.cp_fraction:.1%}',
                     ha='center', va='center', color='white', fontsize=10)
        if row.acb_units:
            axes[0].text(i, row.cp_fraction + row.acb_fraction / 2, f'{row.acb_units} ACB\n{row.acb_fraction:.1%}',
                         ha='center', va='center', color='#222222', fontsize=9)
        axes[0].text(i, 1.02, f'n = {row.units}', ha='center', fontsize=10)
    axes[0].set(xticks=x, xticklabels=tick_labels, ylim=(0, 1.10), ylabel='Proportion of selected units',
                title='CP versus ACB composition')
    axes[0].set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'])
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    distributions = [table.loc[table.recording_id.eq(rid), 'population_rate_hz'].to_numpy() for rid in sessions.recording_id]
    axes[1].boxplot(distributions, positions=x, widths=.55, showfliers=True,
                    medianprops={'color': '#b84b35'}, flierprops={'markersize': 2, 'alpha': .45})
    axes[1].set(xticks=x, xticklabels=tick_labels, ylabel='Mean population firing rate (Hz/unit)',
                title='Two-second cue-window firing rates')
    for axis in axes:
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Session composition and firing rates · populations used by the shared encoder\n'
                 'Session groups follow the majority of that session’s points in the existing UMAP', fontsize=14)
    fig.savefig(output / 'session_firing_rate_anatomy.png', dpi=200, facecolor='white')
    plt.close(fig)


def run(source):
    require_compute()
    source = Path(source)
    cfg = OmegaConf.load(source / 'config.yaml')
    table = pd.read_csv(source / 'coordinates.csv', dtype={'animal': str})
    membership = pd.read_csv(source / 'session_animal_group_counts.csv', dtype={'animal': str}).set_index('recording_id')
    checkpoint = Path(cfg.checkpoint)
    if sha256(checkpoint) != cfg.checkpoint_sha256:
        raise ValueError('Checkpoint differs from the pooled extraction')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    training = OmegaConf.create(saved['config'])
    if set(table.recording_id) != set(cfg.sources) or set(membership.index) != set(cfg.sources):
        raise ValueError('Session membership differs from the saved pooled cohort')
    thresholds = membership.horizontal_split_umap_1.unique()
    if len(thresholds) != 1 or table.trial_key.duplicated().any():
        raise ValueError('Invalid map group definition or duplicate trial identity')
    table['map_group'] = np.where(table.umap_1 < thresholds[0], 'left_map_group', 'right_map_group')
    output = source / 'rate_anatomy'
    output.mkdir(parents=True, exist_ok=False)
    summary = []
    for recording_id, group in table.groupby('recording_id', sort=False):
        with Recording(resolve_recording(recording_id, training.recording_root)) as recording:
            expected = cfg.sources[recording_id]
            _, units = selected_units(recording, training.regions, training.sorting)
            if recording.identity != expected.source_identity or units.source_unit_row.to_list() != list(expected.source_unit_rows):
                raise ValueError(f'Recording or selected unit identity changed: {recording_id}')
            if not units.ccf_acronym.isin(['CP', 'ACB']).all():
                raise ValueError('Unexpected anatomy in selected population')
            counts = cue_counts(recording, units, group.goCue_start_time.to_numpy(),
                                training.model.time_bins, training.bin_size_s)
        half = int(training.model.time_bins)
        seconds = half * float(training.bin_size_s)
        if not np.allclose(group.window_stop_s - group.window_start_s, 2 * seconds):
            raise ValueError('Firing-rate support differs from latent support')
        rates = counts.sum(axis=2, dtype=np.float64) / (2 * seconds)
        table.loc[group.index, 'population_rate_hz'] = rates.mean(axis=1)
        table.loc[group.index, 'pre_cue_rate_hz'] = counts[:, :, :half].sum(axis=(1, 2), dtype=np.float64) / (seconds * len(units))
        table.loc[group.index, 'post_cue_rate_hz'] = counts[:, :, half:].sum(axis=(1, 2), dtype=np.float64) / (seconds * len(units))
        population_rates = rates.mean(axis=1)
        map_counts = group.map_group.value_counts()
        if map_counts.get('left_map_group', 0) != membership.loc[recording_id, 'left_map_group'] or map_counts.get('right_map_group', 0) != membership.loc[recording_id, 'right_map_group']:
            raise ValueError('Map group counts changed')
        row = dict(recording_id=recording_id, animal=group.animal.iloc[0], session=group.session.iloc[0],
                   dominant_map_group=map_counts.idxmax(), trials=len(group), units=len(units),
                   mean_population_rate_hz=float(population_rates.mean()), median_population_rate_hz=float(np.median(population_rates)),
                   rate_q25_hz=float(np.quantile(population_rates, .25)), rate_q75_hz=float(np.quantile(population_rates, .75)))
        for region in ['CP', 'ACB']:
            selected = units.ccf_acronym.eq(region).to_numpy()
            prefix = region.lower()
            row[f'{prefix}_units'] = int(selected.sum())
            row[f'{prefix}_fraction'] = float(selected.mean())
            for sorting in ['sua', 'mua']:
                row[f'{prefix}_{sorting}'] = int((selected & units.decoder_label.eq(sorting)).sum())
            row[f'{prefix}_mean_rate_hz'] = float(rates[:, selected].mean()) if selected.any() else np.nan
            table.loc[group.index, f'{prefix}_rate_hz'] = rates[:, selected].mean(axis=1) if selected.any() else np.nan
        summary.append(row)
        print(f'{row["session"]}: CP={row["cp_units"]}, ACB={row["acb_units"]}; mean rate={row["mean_population_rate_hz"]:.3f} Hz/unit', flush=True)
    sessions = pd.DataFrame(summary)
    anatomy = sessions.groupby('dominant_map_group', as_index=False).agg(
        sessions=('recording_id', 'size'), units=('units', 'sum'), cp_units=('cp_units', 'sum'), acb_units=('acb_units', 'sum'))
    anatomy['cp_fraction'] = anatomy.cp_units / anatomy.units
    anatomy['acb_fraction'] = anatomy.acb_units / anatomy.units
    group_rates = table.groupby('map_group').population_rate_hz.agg(trials='size', mean_hz='mean', median_hz='median')
    table.to_csv(output / 'coordinates.csv', index=False)
    sessions.to_csv(output / 'session_summary.csv', index=False)
    anatomy.to_csv(output / 'anatomy_by_session_group.csv', index=False)
    group_rates.to_csv(output / 'firing_rate_by_map_group.csv')
    OmegaConf.save(OmegaConf.create(dict(
        source=str(source), source_coordinates_sha256=sha256(source / 'coordinates.csv'),
        checkpoint_sha256=cfg.checkpoint_sha256, rate_definition='Exact [-1,+1) s cue interval; spikes / 2 s / selected CP+ACB unit count, including silent units and SUA/MUA.',
        anatomy_definition='Exact checkpoint unit population; each unit counted once per recording. Group summaries assign each session to its majority UMAP group, not trial-weighted.',
        rate_group_definition='Rate group summaries use actual trial positions; session rates average the selected valid cue windows only.',
        horizontal_split_umap_1=float(thresholds[0]),
        interpretation='Descriptive association across four sessions; does not establish the cause of UMAP separation. MUA rates are per sorted unit, not per biological neuron.'
    )), output / 'config.yaml')
    plot_results(table, sessions, output, int(cfg.seed))
    print(anatomy.to_string(index=False), flush=True)
    print(group_rates.to_string(), flush=True)
    print(f'Saved firing-rate and anatomy checks: {output}', flush=True)
