"""Held-out spike-count prediction quality through a recording."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.common.plotting import STYLE


def prediction_scores(observed, predicted):
    """Pearson r and 1-SSE/SST; undefined constant-series scores remain missing."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape or observed.ndim != 1:
        raise ValueError('Expected matching one-dimensional count series')
    if len(observed) < 2 or not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        return np.nan, np.nan
    centered = observed - observed.mean()
    variance = centered @ centered
    if variance == 0:
        return np.nan, np.nan
    residual = observed - predicted
    r_squared = 1 - (residual @ residual) / variance
    predicted_centered = predicted - predicted.mean()
    predicted_variance = predicted_centered @ predicted_centered
    pearson = (centered @ predicted_centered / np.sqrt(variance * predicted_variance)
               if np.ptp(predicted) > 0 and predicted_variance > 0 else np.nan)
    return float(np.clip(pearson, -1, 1)), float(r_squared)


def calculate(source):
    """Score each unit/sub-block on eligible, unsmoothed, full-width bins."""
    source = Path(source)
    config = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(source / 'units.csv')
    audit = pd.read_csv(source / 'subblock_audit.csv')
    counts = np.load(source / 'fine_counts.npy', mmap_mode='r')
    with np.load(source / 'profiles.npz') as profiles:
        coefficients = profiles['cv_coefficients']
        if not np.array_equal(profiles['global_unit_id'], units.global_unit_id.to_numpy(str)):
            raise ValueError('Profile and spike-count unit order differ')
    with np.load(source / 'design.npz') as saved:
        matrix, category = saved['matrix'], saved['category']
        widths = np.diff(saved['edges_s'])
        group, fold_for_group = saved['group'], saved['cv_fold_for_group']
        valid = saved['valid']
        if not np.array_equal(saved['cv_fold_for_bin'], fold_for_group[group]):
            raise ValueError('Saved time bins disagree with held-out fold assignment')
    if counts.shape != (len(units), len(widths)):
        raise ValueError('Spike-count dimensions do not match units and time bins')
    full_width = np.isclose(widths, float(config.bin_size_s), atol=1e-8, rtol=0)
    rows = []
    for block in audit.itertuples(index=False):
        selected = np.flatnonzero(valid & full_width & (group == block.subblock))
        fold = int(fold_for_group[block.subblock])
        if fold != block.fold:
            raise ValueError('Audit and design disagree on held-out fold')
        for index, unit in units.iterrows():
            beta = coefficients[index, fold]
            observed = np.asarray(counts[index, selected], dtype=float)
            pearson = r_squared = np.nan
            status = 'unavailable_fit'
            if np.isfinite(beta).all():
                rates = np.exp(matrix @ beta)
                predicted = rates[category[selected]] * widths[selected]
                if not np.isfinite(predicted).all():
                    raise ValueError('Nonfinite expected spike counts')
                pearson, r_squared = prediction_scores(observed, predicted)
                status = ('insufficient_bins' if len(selected) < 2 else
                          'constant_observed' if np.ptp(observed) == 0 else
                          'constant_prediction' if np.ptp(predicted) == 0 else 'scored')
            rows.append(dict(global_unit_id=unit.global_unit_id, id=unit.id,
                sorting=unit.decoder_label, region=unit.ccf_acronym,
                subblock=block.subblock, block=block.block, fold=fold,
                start_s=block.start_s, stop_s=block.stop_s,
                midpoint_min=(block.start_s + block.stop_s) / 120,
                n_bins=len(selected), spikes=int(observed.sum()),
                pearson_r=pearson, r_squared=r_squared, status=status))
    details = dict(animal=str(config.animal), session=str(config.session),
                   bin_size_s=float(config.bin_size_s),
                   excluded_split_bins=int((valid & ~full_width).sum()))
    return pd.DataFrame(rows), audit, details


def plot(source, output, view='population', unit_id=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    scores, audit, details = calculate(source)
    if view == 'unit':
        scores = scores.loc[scores.id.eq(unit_id)].copy()
        if scores.empty or scores.global_unit_id.nunique() != 1:
            raise ValueError('Choose one unit ID present in this recording')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / 'prediction_scores.csv', index=False)
    summary = []
    for subblock, rows in scores.groupby('subblock', sort=True):
        row = dict(subblock=subblock, midpoint_min=rows.midpoint_min.iloc[0])
        for metric in ['pearson_r', 'r_squared']:
            values = rows[metric].dropna()
            row.update({f'{metric}_n':len(values),
                        f'{metric}_median':values.median(),
                        f'{metric}_q25':values.quantile(.25),
                        f'{metric}_q75':values.quantile(.75)})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'population_summary.csv', index=False)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
        for ax, metric, label in zip(axes, ['pearson_r', 'r_squared'], ['Pearson r', 'R²']):
            if view == 'all':
                for _, rows in scores.groupby('global_unit_id', sort=False):
                    ax.plot(rows.midpoint_min, rows[metric], color='#326d9b', alpha=.12, lw=.65)
            if view == 'population':
                ax.fill_between(summary.midpoint_min, summary[f'{metric}_q25'],
                                summary[f'{metric}_q75'], color='#326d9b', alpha=.2,
                                label='Middle 50% of units')
            ax.plot(summary.midpoint_min, summary[f'{metric}_median'], '-o',
                    color='#245780', ms=3, lw=1.7,
                    label=f'Unit {unit_id}' if view == 'unit' else 'Median across units')
            for boundary in audit.loc[audit.fold.eq(0), 'start_s'].iloc[1:]:
                ax.axvline(boundary / 60, color='#b8c1cc', lw=.8, ls=':')
            ax.axhline(0, color='#64748b', lw=.9, ls='--')
            ax.set_ylabel(label)
            ax.grid(axis='y', alpha=.15)
        axes[0].legend(loc='best', fontsize=9)
        axes[1].set_xlabel('Recording time (minutes)')
        axes[1].set_xlim(audit.start_s.iloc[0] / 60, audit.stop_s.iloc[-1] / 60)
        fig.suptitle(f'{details["animal"]} · {details["session"].split("_")[0]} — held-out spike prediction',
                     fontsize=14, x=.08, ha='left')
        fig.text(.08, .91, 'Unsmoothed 20-ms spike counts · all eligible task time · one point per held-out sub-block', fontsize=10)
        n_min = int(summary.pearson_r_n.min()); n_max = int(summary.pearson_r_n.max())
        fig.text(.08, .035,
                 f'Dotted lines: nine trial blocks. Pearson r: {n_min}–{n_max} scorable units per point.\n'
                 'R² = 1 − SSE/SST; negative values retained. Undefined scores omitted; no fit-quality selection.',
                 fontsize=9, color='#526071')
        fig.subplots_adjust(left=.08, right=.98, top=.85, bottom=.17, hspace=.18)
        target = output / 'prediction_quality_over_time.png'
        fig.savefig(target, dpi=180)
        plt.close(fig)
    print(f'Saved {target}\nExcluded {details["excluded_split_bins"]} split-width bins; retained full 20-ms bins.')
    return target


def plot_block_rates(source, output):
    """Average observed spikes over eligible time in each consecutive trial block."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    source, output = Path(source), Path(output)
    config = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(source / 'units.csv')
    audit = pd.read_csv(source / 'subblock_audit.csv')
    counts = np.load(source / 'block_counts.npy', mmap_mode='r')
    with np.load(source / 'design.npz') as saved:
        exposure = saved['block_exposure_s'].sum(axis=1)
    if counts.shape[:2] != (len(units), len(audit)) or len(exposure) != len(audit):
        raise ValueError('Counts, units, exposure and sub-block audit disagree')
    if not np.array_equal(audit.subblock, np.arange(len(audit))):
        raise ValueError('Sub-block audit must be in saved chronological order')
    np.testing.assert_allclose(exposure, audit.valid_s, rtol=1e-10, atol=1e-8)
    blocks = audit.groupby('block', sort=True).agg(start_s=('start_s', 'min'),
        stop_s=('stop_s', 'max'), eligible_s=('valid_s', 'sum'))
    block_spikes = np.column_stack([
        counts[:, audit.block.eq(block).to_numpy(), :].sum(axis=(1, 2))
        for block in blocks.index])
    seconds = blocks.eligible_s.to_numpy()
    if np.any(seconds <= 0):
        raise ValueError('Every block requires positive eligible duration')
    rates = block_spikes / seconds
    session_mean = block_spikes.sum(axis=1) / seconds.sum()
    relative = np.divide(rates, session_mean[:, None], out=np.full_like(rates, np.nan),
                         where=session_mean[:, None] > 0)
    np.testing.assert_allclose(block_spikes.sum(axis=1), units.eligible_spikes)
    active = session_mean > 0
    np.testing.assert_allclose((relative[active] * seconds).sum(axis=1) / seconds.sum(), 1.)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for column, (block, metadata) in enumerate(blocks.iterrows()):
        part = units[['global_unit_id', 'id', 'ccf_acronym', 'decoder_label', 'depth']].copy()
        part['neuron_row'] = np.arange(1, len(units) + 1)
        part['block'] = int(block) + 1
        part['start_s'], part['stop_s'] = metadata.start_s, metadata.stop_s
        part['eligible_s'] = metadata.eligible_s
        part['spikes'] = block_spikes[:, column].astype(np.int64)
        part['rate_hz'], part['session_mean_hz'] = rates[:, column], session_mean
        part['relative_to_session_mean'] = relative[:, column]
        rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(output / 'block_firing_rates.csv', index=False)
    edges = np.r_[blocks.start_s.to_numpy(), blocks.stop_s.iloc[-1]] / 60
    centers = .5 * (edges[:-1] + edges[1:])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
        raw = axes[0].pcolormesh(edges, np.arange(len(units) + 1), rates,
                                cmap='viridis', vmin=0, vmax=max(float(rates.max()), 1), shading='flat')
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#b8bcc4')
        normalized = axes[1].pcolormesh(edges, np.arange(len(units) + 1), relative,
            cmap=cmap, norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(2., float(np.nanmax(relative)))), shading='flat')
        fig.colorbar(raw, ax=axes[0], pad=.025, fraction=.045, label='Average firing rate (Hz)')
        fig.colorbar(normalized, ax=axes[1], pad=.025, fraction=.045,
                     label='Block rate / session mean (1 = unchanged)', ticks=[0, 1, 2, 4, 6, 8])
        axes[0].set_title('Observed firing rate', pad=32)
        axes[1].set_title('Relative to each neuron’s session mean', pad=32)
        for ax in axes:
            ax.set_ylim(len(units), 0)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xlabel('Recording time (minutes)')
            ax.set_xticks(np.arange(0, edges[-1] + 1, 10))
            top = ax.secondary_xaxis('top')
            top.set_xticks(centers, [str(i + 1) for i in range(len(blocks))])
            top.tick_params(length=0, labelsize=9)
            for edge in edges[1:-1]:
                ax.axvline(edge, color='white', alpha=.3, lw=.5)
            for start in np.flatnonzero(units.ccf_acronym.ne(units.ccf_acronym.shift()))[1:]:
                ax.axhline(start, color='white', lw=1)
        axes[0].set_ylabel('Neuron row · grouped by region, then probe depth')
        axes[0].set_yticks([.5, 99.5, 199.5, len(units) - .5], [1, 100, 200, len(units)])
        fig.suptitle(f'{config.animal} · {str(config.session).split("_")[0]} — firing rates across nine blocks',
                     fontsize=15, x=.08, ha='left')
        labels = ', '.join(f'{region}: {len(group)}' for region, group in units.groupby('ccf_acronym', sort=False))
        fig.text(.08, .92, f'All {len(units)} GLM units ({labels}) · same neuron order in both panels', fontsize=10)
        fig.text(.08, .045,
                 'Each cell = total spikes / eligible seconds in one block; all eligible task time, no model predictions.\n'
                 f'Top numbers label blocks 1–{len(blocks)}. Relative colors center at 1; {sum(~active)} silent units are gray. No values clipped.',
                 fontsize=9, color='#526071')
        fig.subplots_adjust(left=.08, right=.96, bottom=.14, top=.84, wspace=.3)
        target = output / 'block_firing_rates.png'
        fig.savefig(target, dpi=180)
        plt.close(fig)
    print(f'Saved {target}')
    return target
