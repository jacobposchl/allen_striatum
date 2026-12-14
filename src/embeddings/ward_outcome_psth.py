"""Observed outcome-aligned firing rates in a fixed embedding-cluster order."""
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list
from scipy.ndimage import gaussian_filter1d

from src.data.recording import Recording
from src.data.task import read_trials


def run(cfg):
    folder = Path(cfg.analysis_folder)
    output = folder / 'ward_outcome_psth'
    output.mkdir(exist_ok=True)
    units = pd.read_csv(folder / 'ward_ordered_units.csv')
    original = pd.read_csv(folder / 'umap_coordinates_excluding_2025-04-08.csv')
    tree = pd.read_csv(folder / 'ward_linkage.csv').to_numpy()
    leaf_order = leaves_list(tree)
    keys = ['recording_id', 'source_unit_row']
    if not units[keys].equals(original.iloc[leaf_order][keys].reset_index(drop=True)):
        raise ValueError('Saved Ward ordering does not match the linkage tree')
    if units[keys].duplicated().any():
        raise ValueError('Duplicate neuron identities')
    cluster = fcluster(tree, t=int(cfg.display_groups), criterion='maxclust')[leaf_order]
    ordered_groups = list(dict.fromkeys(cluster))
    units['display_group'] = pd.Series(cluster).map({v: i+1 for i, v in enumerate(ordered_groups)})
    dt = float(cfg.bin_size_s)
    bins = round((cfg.before_s + cfg.after_s) / dt)
    edges = np.arange(bins+1)*dt - cfg.before_s
    if not np.isclose(edges[-1], cfg.after_s):
        raise ValueError('Window length must be divisible by bin size')
    centers = (edges[:-1]+edges[1:])/2
    rates = np.full((2, len(units), bins), np.nan)
    audits, summaries = [], []
    for recording_id, group in units.groupby('recording_id', sort=False):
        with Recording(Path(cfg.recording_root) / (recording_id+'.h5')) as recording:
            trials = read_trials(recording, origin=0)
            t = trials.outcome_time.to_numpy()
            choice = trials.animal_response.isin([0, 1])
            valid = (choice & trials.rewarded.isin([0, 1]) & trials.auto_waterL.eq(0)
                     & trials.auto_waterR.eq(0) & trials.stop_time.gt(trials.start_time)
                     & trials.goCue_start_time.ge(trials.start_time)
                     & trials.outcome_time.ge(trials.goCue_start_time)
                     & trials.outcome_time.lt(trials.stop_time)
                     & trials.reward_delay.ge(0) & np.isfinite(t))
            if 'outcome_precedes_cue' in trials:
                valid &= ~trials.outcome_precedes_cue.astype(bool)
            # Keep complete windows within one trial and one eligible behavior interval.
            domains = recording.intervals('behavior', buffer_s=3)
            covered = np.any((t[:, None]+edges[0] >= domains[:, 0])
                             & (t[:, None]+edges[-1] <= domains[:, 1]), axis=1)
            within_trial = ((t+edges[0] >= trials.start_time) & (t+edges[-1] <= trials.stop_time))
            trials['included'] = valid & covered & within_trial
            trials['recording_id'] = recording_id
            trials['exclusion_reason'] = np.where(~valid, 'invalid_or_nonchoice_or_auto_water',
                np.where(~covered | ~within_trial, 'incomplete_window', ''))
            audits.append(trials[['recording_id', 'source_trial_row', 'animal_response', 'rewarded',
                                  'outcome_time', 'included', 'exclusion_reason']])
            selected = trials[trials.included]
            trial_edges = [selected.loc[selected.rewarded.eq(value), 'outcome_time'].to_numpy()[:, None]+edges
                           for value in [1, 0]]
            counts = [len(x) for x in trial_edges]
            if min(counts) == 0:
                raise ValueError(f'{recording_id} has no usable reward or omission trials')
            units.loc[group.index, 'reward_trials'] = counts[0]
            units.loc[group.index, 'omission_trials'] = counts[1]
            summaries.append(dict(recording_id=recording_id, units=len(group), total_trials=len(trials),
                                  reward_trials=counts[0], omission_trials=counts[1],
                                  excluded_trials=int((~trials.included).sum())))
            for row, unit in group.iterrows():
                stored_unit = recording.units.iloc[int(unit.source_unit_row)]
                if str(stored_unit.id) != str(unit.id):
                    raise ValueError('Source unit identity changed')
                spikes = recording.spikes(int(unit.source_unit_row))
                if not np.isfinite(spikes).all() or np.any(np.diff(spikes) < 0):
                    raise ValueError('Invalid spike timestamps')
                for condition, absolute_edges in enumerate(trial_edges):
                    values = np.diff(np.searchsorted(spikes, absolute_edges, side='left'), axis=1)
                    rates[condition, row] = values.mean(axis=0)/dt
            print(f'{recording_id}: {len(group)} units, {counts[0]} reward / {counts[1]} omission trials', flush=True)
    if not np.isfinite(rates).all():
        raise ValueError('Some neuron PSTHs are missing')
    smoothed = gaussian_filter1d(rates, sigma=cfg.smoothing_sigma_s/dt, axis=-1, mode='reflect')
    # One scale per neuron, shared across both conditions; equal condition weighting.
    joint_mean = smoothed.mean(axis=(0, 2))
    joint_std = smoothed.std(axis=(0, 2))
    zscore = np.divide(smoothed-joint_mean[None, :, None], joint_std[None, :, None],
                       out=np.zeros_like(smoothed), where=joint_std[None, :, None] > 1e-12)
    units.to_csv(output / 'ordered_units.csv', index=False)
    pd.concat(audits, ignore_index=True).to_csv(output / 'trial_inclusion.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'session_trial_counts.csv', index=False)
    np.savez_compressed(output / 'trial_averaged_activity.npz', conditions=np.array(['reward', 'omission']),
                        bin_edges_s=edges, bin_centers_s=centers, rate_hz=rates,
                        smoothed_rate_hz=smoothed, shared_condition_zscore=zscore)
    OmegaConf.save(cfg, output / 'config.yaml')
    plot(cfg, output, units, tree, edges, smoothed, zscore, summary)
    print(f'Completed {len(units)} neurons; {summary.reward_trials.sum()} reward and {summary.omission_trials.sum()} omission trials. Output: {output}', flush=True)


def plot(cfg, output, units, tree, edges, rates, zscore, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, to_rgba
    from matplotlib.lines import Line2D

    n = len(units)
    groups = units.display_group.to_numpy(int)
    boundaries = np.flatnonzero(np.diff(groups))+1
    starts, stops = np.r_[0, boundaries], np.r_[boundaries, n]
    colors = plt.get_cmap('tab10').colors
    cell_colors = {'D1': '#2378B5', 'D2': '#E58928', 'Unlabeled': '#C8CDD3'}
    vmax = max(.2, float(np.quantile(rates, cfg.rate_color_quantile)))
    for condition, name in enumerate(['reward', 'omission']):
        fig = plt.figure(figsize=(16, 13))
        y, h = .14, .72
        ax_tree = fig.add_axes([.035, y, .14, h])
        result = dendrogram(tree, orientation='left', no_labels=True, color_threshold=0,
                            above_threshold_color='#667085', ax=ax_tree)
        assert np.array_equal(result['leaves'], leaves_list(tree))
        ax_tree.invert_yaxis()
        ax_tree.set(yticks=[], xlabel='Ward height', title='Embedding clustering')
        ax_tree.spines[['top', 'right', 'left']].set_visible(False)
        ax_group = fig.add_axes([.185, y, .012, h])
        rgba = np.array([to_rgba(colors[(g-1)%10]) for g in groups])
        ax_group.imshow(rgba[:, None], aspect='auto', extent=[0, 1, n, 0], interpolation='nearest')
        ax_group.set_xticks([])
        ax_group.set_yticks((starts+stops)/2, labels=[f'G{g}' for g in groups[starts]])
        ax_group.tick_params(length=0, labelsize=8, pad=2)
        ax_cell = fig.add_axes([.205, y, .01, h])
        ax_cell.imshow(np.array([to_rgba(cell_colors[v]) for v in units.label])[:, None],
                       aspect='auto', extent=[0, 1, n, 0], interpolation='nearest')
        ax_cell.set(xticks=[], yticks=[])
        for a in [ax_cell, ax_group]:
            for spine in a.spines.values():
                spine.set_visible(False)
        for left, values, title, cmap, norm, limits, label in [
            (.255, rates[condition], 'Trial-averaged firing rate', 'magma', LogNorm(.1, vmax), {}, 'Firing rate (Hz; log)'),
            (.635, zscore[condition], 'Within-neuron normalized response', 'RdBu_r', None,
             dict(vmin=-cfg.z_color_limit, vmax=cfg.z_color_limit), 'Shared-condition z score')]:
            ax = fig.add_axes([left, y, .285, h])
            image = ax.imshow(values, extent=[edges[0], edges[-1], n, 0], aspect='auto',
                              interpolation='nearest', cmap=cmap, norm=norm, **limits)
            ax.axvline(0, color='#263238' if norm is None else 'white', ls='--', lw=.8)
            for boundary in boundaries:
                ax.axhline(boundary, color='#333333', lw=.65, alpha=.7)
            ax.set(title=title, xlabel='Time from outcome (s)', xticks=[-2, -1, 0, 1, 2, 3])
            ax.set_yticks([.5, 249.5, 499.5, 749.5, n-.5], labels=['1', '250', '500', '750', str(n)])
            ax.set_ylabel('')
            cax = fig.add_axes([left+.292, y, .012, h])
            bar = fig.colorbar(image, cax=cax, extend='both' if norm is None else 'max')
            bar.set_label(label)
            bar.minorticks_off()
        trial_counts = summary[name+'_trials']
        ordering_label = cfg.get('ordering_label', 'activity in embedding-cluster order')
        fig.suptitle(f'{"Rewarded" if name == "reward" else "Omission"} trials · {ordering_label}',
                     fontsize=21, weight='bold', y=.975)
        fig.text(.5, .937, f'{n:,} CP/ACB units · 10 sessions · {trial_counts.sum():,} trials total '
                 f'({trial_counts.min()}–{trial_counts.max()} per session) · April 8 excluded', ha='center', fontsize=12)
        handles = [Line2D([], [], marker='s', linestyle='', color=color, markersize=7,
                          label='Untagged' if label == 'Unlabeled' else label)
                   for label, color in cell_colors.items()]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .922), ncol=3, frameon=False)
        fig.text(.06, .065, f'Identical neuron order, group boundaries and color scales in both outcome figures. '
                 f'{cfg.display_groups} Ward display groups; the group count is chosen for visualization.\n'
                 '50 ms bins; Gaussian smoothing σ = 100 ms. Rates average trials within each neuron’s own session; left/right choices pooled.\n'
                 'Right: each neuron centered/scaled across both condition-averaged time courses jointly; this is not a significance score.\n'
                 'Outcome = recorded choice/outcome time + reward delay; omissions are unrewarded choices. No-response and auto-water trials excluded.',
                 fontsize=10, color='#526171', va='top')
        fig.savefig(output / f'{name}_trial_average_ward_order.png', dpi=180, facecolor='white')
        plt.close(fig)


def replot_rate_regressed(folder):
    """Reorder cached observed PSTHs by the residual-embedding Ward tree."""
    folder = Path(folder)
    source = folder / 'ward_outcome_psth'
    residual = folder / 'log_rate_regressed'
    output = residual / 'ward_outcome_psth'
    output.mkdir(exist_ok=True)
    cfg = OmegaConf.load(source / 'config.yaml')
    cfg.ordering_label = 'rate-regressed Ward order'
    cfg.cached_psth_source = str(source)
    cfg.clustering_source = str(residual)
    old_units = pd.read_csv(source / 'ordered_units.csv')
    units = pd.read_csv(residual / 'ward_ordered_units.csv')
    coordinates = pd.read_csv(residual / 'unit_coordinates.csv')
    tree = pd.read_csv(residual / 'ward_linkage.csv').to_numpy()
    leaves = leaves_list(tree)
    keys = ['recording_id', 'source_unit_row']
    if not units[keys].equals(coordinates.iloc[leaves][keys].reset_index(drop=True)):
        raise ValueError('Residual Ward ordering does not match its tree')
    old_index = pd.MultiIndex.from_frame(old_units[keys])
    new_index = pd.MultiIndex.from_frame(units[keys])
    if not old_index.is_unique or not new_index.is_unique or set(old_index) != set(new_index):
        raise ValueError('Cached PSTHs and residual clustering must contain exactly the same neurons')
    rows = old_index.get_indexer(new_index)
    groups = fcluster(tree, t=int(cfg.display_groups), criterion='maxclust')[leaves]
    mapping = {v: i+1 for i, v in enumerate(dict.fromkeys(groups))}
    units['display_group'] = [mapping[v] for v in groups]
    for field in ['reward_trials', 'omission_trials']:
        units[field] = old_units.iloc[rows][field].to_numpy()
    with np.load(source / 'trial_averaged_activity.npz') as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    for name in ['rate_hz', 'smoothed_rate_hz', 'shared_condition_zscore']:
        previous = arrays[name]
        arrays[name] = previous[:, rows, :]
        if not np.array_equal(arrays[name][:, np.argsort(rows), :], previous):
            raise ValueError('Reordering changed the cached trial-average values')
    units.to_csv(output / 'ordered_units.csv', index=False)
    np.savez_compressed(output / 'trial_averaged_activity.npz', **arrays)
    OmegaConf.save(cfg, output / 'config.yaml')
    summary = pd.read_csv(source / 'session_trial_counts.csv')
    plot(cfg, output, units, tree, arrays['bin_edges_s'], arrays['smoothed_rate_hz'],
         arrays['shared_condition_zscore'], summary)
    print(f'Reordered {len(units)} neurons using residual Ward clustering. Cached activity values unchanged. Output: {output}', flush=True)


def plot_cluster_responses(folder):
    """Overlay condition means across neurons in each saved Ward display group."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = Path(folder)
    units = pd.read_csv(folder / 'ordered_units.csv')
    cfg = OmegaConf.load(folder / 'config.yaml')
    with np.load(folder / 'trial_averaged_activity.npz') as saved:
        conditions = saved['conditions'].tolist()
        time = saved['bin_centers_s'].copy()
        arrays = {name: saved[name].copy() for name in ['smoothed_rate_hz', 'shared_condition_zscore']}
    groups = sorted(units.display_group.unique())
    if groups != list(range(1, 7)) or conditions != ['reward', 'omission']:
        raise ValueError('Expected the six saved Ward groups and reward/omission conditions')
    if any(a.shape != (2, len(units), len(time)) or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Cached responses must be finite and match the neuron table')
    rows = []
    colors = ['#2378B5', '#E58928']
    for field, suffix, ylabel in [
        ('shared_condition_zscore', 'normalized', 'Mean shared-condition z score'),
        ('smoothed_rate_hz', 'hz', 'Mean firing rate (Hz)')]:
        normalized = field == 'shared_condition_zscore'
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=normalized)
        for group, ax in zip(groups, axes.flat):
            keep = units.display_group.eq(group).to_numpy()
            means = arrays[field][:, keep].mean(axis=1)
            for index, (condition, color) in enumerate(zip(conditions, colors)):
                ax.plot(time, means[index], color=color, lw=2, label=condition.capitalize())
                rows.extend(dict(group=int(group), condition=condition, measure=field,
                                 time_s=float(t), mean=float(v), n_units=int(keep.sum()))
                            for t, v in zip(time, means[index]))
            ax.axvline(0, color='#657080', ls='--', lw=1, alpha=.8)
            if normalized:
                ax.axhline(0, color='#9BA4AF', lw=.7, alpha=.5)
            ax.set_title(f'G{group} · {keep.sum()} neurons', loc='left', weight='bold', fontsize=13)
            ax.set(xlim=(-cfg.before_s, cfg.after_s), xticks=[-2, -1, 0, 1, 2, 3])
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.15)
        for ax in axes[-1]:
            ax.set_xlabel('Time from outcome (s)')
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        fig.suptitle('Rate-regressed Ward groups · average reward and omission responses',
                     fontsize=18, weight='bold', y=.98)
        fig.text(.5, .93, f'{len(units):,} CP/ACB neurons · six existing groups · April 8 excluded',
                 ha='center', fontsize=12)
        fig.legend(handles=[Line2D([], [], color=c, lw=2, label=v)
                            for c, v in zip(colors, ['Reward', 'Omission'])],
                   loc='upper center', bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
        detail = ('Each neuron uses the same centering/scaling across both conditions. Shared y-axis limits across groups.'
                  if normalized else 'Observed firing rates in Hz; independent y-axis limits per group for readability.')
        fig.text(.065, .035, 'Equal weight per neuron after averaging trials within its own session; same neurons in both conditions.\n'
                 f'{detail}\n'
                 f'{cfg.bin_size_s*1000:g} ms bins; Gaussian smoothing σ = {cfg.smoothing_sigma_s*1000:g} ms. '
                 'Groups come from residual embeddings; firing responses themselves were not rate-regressed.',
                 fontsize=10, color='#526171')
        fig.subplots_adjust(left=.065, right=.98, bottom=.16, top=.83, wspace=.25, hspace=.30)
        fig.savefig(folder / f'cluster_reward_omission_means_{suffix}.png', dpi=180, facecolor='white')
        plt.close(fig)
    pd.DataFrame(rows).to_csv(folder / 'cluster_reward_omission_means.csv', index=False)
    print(f'Saved six-cluster overlays (normalized and Hz), using {len(units)} neurons: {folder}', flush=True)


def plot_cluster_cell_types(folder, group=2):
    """Compare observed reward/omission means by cell type inside one Ward group."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = Path(folder)
    units = pd.read_csv(folder / 'ordered_units.csv', dtype={'animal': str})
    cfg = OmegaConf.load(folder / 'config.yaml')
    with np.load(folder / 'trial_averaged_activity.npz') as saved:
        conditions = saved['conditions'].tolist()
        time = saved['bin_centers_s'].copy()
        arrays = {name: saved[name].copy() for name in ['shared_condition_zscore', 'smoothed_rate_hz']}
    if conditions != ['reward', 'omission'] or any(a.shape != (2, len(units), len(time)) for a in arrays.values()):
        raise ValueError('Response arrays do not match neuron metadata or expected condition order')
    selected = units[units.display_group.eq(group)]
    if selected.empty:
        raise ValueError(f'No neurons in G{group}')
    types = ['D1', 'D2', 'Unlabeled']
    if not set(types).issubset(selected.label.unique()):
        raise ValueError('All three cell-type categories are required for this view')
    composition = selected.groupby('label').agg(n_units=('id', 'size'),
        n_sessions=('recording_id', 'nunique'), n_animals=('animal', 'nunique'))
    composition.to_csv(folder / f'g{group}_cell_type_composition.csv')
    pd.crosstab(selected.label, selected.animal).to_csv(folder / f'g{group}_cell_type_animal_counts.csv')
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey='row')
    rows = []
    colors = ['#2378B5', '#E58928']
    for column, label in enumerate(types):
        keep = (units.display_group.eq(group) & units.label.eq(label)).to_numpy()
        display_label = 'Untagged' if label == 'Unlabeled' else label
        for row, (field, ylabel) in enumerate([
            ('shared_condition_zscore', 'Mean shared-condition z score'),
            ('smoothed_rate_hz', 'Mean firing rate (Hz)')]):
            ax = axes[row, column]
            means = arrays[field][:, keep].mean(axis=1)
            for index, (condition, color) in enumerate(zip(conditions, colors)):
                ax.plot(time, means[index], color=color, lw=2.2)
                rows.extend(dict(cell_type=display_label, condition=condition, measure=field,
                                 time_s=float(t), mean=float(v), n_units=int(keep.sum()))
                            for t, v in zip(time, means[index]))
            ax.axvline(0, color='#657080', ls='--', lw=1, alpha=.8)
            if row == 0:
                ax.axhline(0, color='#9BA4AF', lw=.7, alpha=.5)
                counts = composition.loc[label]
                ax.set_title(f'{display_label} · {counts.n_units} neurons\n'
                             f'{counts.n_sessions} sessions · {counts.n_animals} animals',
                             loc='left', weight='bold', fontsize=12)
            if column == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel('Time from outcome (s)')
            ax.set(xlim=(-cfg.before_s, cfg.after_s), xticks=[-2, -1, 0, 1, 2, 3])
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.15)
    fig.suptitle(f'G{group} · reward and omission responses by cell type', fontsize=20, weight='bold', y=.98)
    fig.text(.5, .935, 'Same rate-regressed Ward cluster · equal weight per neuron · April 8 excluded',
             ha='center', fontsize=12)
    fig.legend(handles=[Line2D([], [], color=c, lw=2.2, label=v)
                        for c, v in zip(colors, ['Reward', 'Omission'])],
               loc='upper center', bbox_to_anchor=(.5, .924), ncol=2, frameon=False)
    d1_animals = selected.loc[selected.label.eq('D1'), 'animal'].value_counts()
    sampling_note = f'D1 sampling: {d1_animals.iloc[0]} of {d1_animals.sum()} units from animal {d1_animals.index[0]}. '
    sampling_note += f'D2 sample: {composition.loc["D2", "n_units"]} units. Cell-type averages can also reflect animal/session differences.'
    fig.text(.065, .035, 'Top: each neuron centered/scaled jointly across both condition-averaged time courses. Bottom: observed firing rates.\n'
             'Shared y-axis limits within each row; unchanged trial selection. 50 ms bins; Gaussian smoothing σ = 100 ms.\n'
             + sampling_note, fontsize=10, color='#526171')
    fig.subplots_adjust(left=.065, right=.98, bottom=.16, top=.82, wspace=.22, hspace=.28)
    fig.savefig(folder / f'g{group}_cell_type_reward_omission.png', dpi=180, facecolor='white')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(folder / f'g{group}_cell_type_reward_omission_means.csv', index=False)
    print(composition.to_string(), flush=True)
    print(f'Saved G{group} cell-type comparison: {folder}', flush=True)
