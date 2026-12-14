"""Display overlapping-window group assignments without implying single-trial states."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd
from omegaconf import OmegaConf


def run(groups_dir, session, unit):
    cfg = OmegaConf.load(groups_dir / 'config.yaml')
    table = pd.read_csv(groups_dir / 'window_groups.csv')
    selected = table[table.session.eq(session) & table.unit_id.eq(unit)].copy()
    if selected.empty:
        raise ValueError(f'No saved windows for {session}, U{unit}')
    selected = selected.sort_values('first_trial')
    # The candidate pool also contains a reference-only window off the regular grid.
    stride = 5
    origin = table.loc[table.session.eq(session), 'first_trial'].min()
    selected = selected[(selected.first_trial - origin) % stride == 0].copy()
    if not (selected.last_trial - selected.first_trial).eq(19).all():
        raise ValueError('This figure expects 20-trial response averages.')
    from pathlib import Path
    with np.load(Path(cfg.input) / 'cache/window_means.npz') as cache:
        observed = cache['observed_hz'][selected.index]
        reconstructed = cache['reconstructed_hz'][selected.index]
    selected['window_center_trial'] = (selected.first_trial + selected.last_trial) / 2
    adjacent = selected.first_trial.diff().eq(stride)
    selected['changed_from_previous_window'] = adjacent & selected.group.ne(selected.group.shift())
    selected['adjacent_to_previous_window'] = adjacent
    output = groups_dir / f'neuron_transitions_{session}_U{unit}'
    output.mkdir(exist_ok=True)
    selected.to_csv(output / 'window_assignments.csv', index=False)
    transitions = selected.loc[adjacent, ['group']].copy()
    transitions['previous_group'] = selected.group.shift().loc[adjacent].astype(int)
    transitions.groupby(['previous_group', 'group']).size().rename('window_steps').to_csv(
        output / 'transition_counts.csv')

    centers = selected.window_center_trial.to_numpy()
    full_centers = np.arange(centers.min(), centers.max() + stride, stride)
    slots = np.rint((centers - centers.min()) / stride).astype(int)
    edges = np.r_[full_centers - stride / 2, full_centers[-1] + stride / 2]
    times = -.5 + (np.arange(observed.shape[1]) + .5) * .1
    time_edges = -.5 + np.arange(observed.shape[1] + 1) * .1
    occupied = sorted(selected.group.unique())
    palette = plt.get_cmap('tab10').colors
    colors = {g: palette[(g - 1) % len(palette)] for g in occupied}
    group_cmap = ListedColormap([colors[g] for g in occupied])
    labels = np.full(len(full_centers), np.nan)
    for i, group in enumerate(occupied):
        labels[slots[selected.group.to_numpy() == group]] = i

    fig = plt.figure(figsize=(15, 10))
    grid = fig.add_gridspec(4, len(occupied), height_ratios=[.6, 1.5, 1.5, 1.5],
                           left=.07, right=.89, bottom=.10, top=.87, hspace=.65, wspace=.3)
    ax = fig.add_subplot(grid[0, :])
    ax.pcolormesh(edges, [0, 1], labels[None], cmap=group_cmap,
                  norm=BoundaryNorm(np.arange(len(occupied) + 1) - .5, len(occupied)))
    for group in occupied:
        rows = selected[selected.group.eq(group)]
        ax.scatter(rows.window_center_trial, np.full(len(rows), .5), s=9, color='white', alpha=.5)
    ax.set(yticks=[], title='Assigned reconstructed-response group', xlim=(edges[0], edges[-1]))
    ax.tick_params(labelbottom=False)
    for group in occupied:
        ax.plot([], [], lw=8, color=colors[group], label=f'Group {group}: {(selected.group == group).sum()} windows')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.85), ncol=len(occupied), frameon=False)
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)

    for row, curves, title in [(1, reconstructed, 'Reconstructed response shape'),
                                (2, observed, 'Observed response shape')]:
        centered = curves - curves.mean(axis=1, keepdims=True)
        shape = centered / np.maximum(np.sqrt(np.mean(centered ** 2, axis=1, keepdims=True)), 1e-8)
        display = np.full((len(full_centers), len(times)), np.nan)
        display[slots] = shape
        heat_ax = fig.add_subplot(grid[row, :], sharex=ax)
        im = heat_ax.pcolormesh(edges, time_edges, display.T, cmap='RdBu_r', vmin=-2, vmax=2)
        heat_ax.axhline(0, color='black', lw=.7, alpha=.6)
        heat_ax.set(ylabel='Time from bout onset (s)', title=title)
        if row == 2:
            heat_ax.set_xlabel('Original trial index (center of 20-trial window)')
        else:
            heat_ax.tick_params(labelbottom=False)
        cax = fig.add_axes([.905, heat_ax.get_position().y0, .012, heat_ax.get_position().height])
        fig.colorbar(im, cax=cax, label='Within-window shape (z)', extend='both')

    for column, group in enumerate(occupied):
        curve_ax = fig.add_subplot(grid[3, column])
        mask = selected.group.to_numpy() == group
        curve_ax.plot(times, observed[mask].mean(axis=0), color=colors[group], lw=2, label='Observed')
        curve_ax.plot(times, reconstructed[mask].mean(axis=0), color='black', ls='--', lw=1.8,
                      label='Reconstructed')
        curve_ax.axvline(0, color='.7', lw=.8)
        curve_ax.set(title=f'Group {group} · {mask.sum()} windows', xlabel='Time from bout onset (s)',
                     ylabel='Mean firing rate (Hz)')
        curve_ax.spines[['right', 'top']].set_visible(False)
        if column == 0:
            curve_ax.legend(frameon=False, fontsize=9)
    changes = int(selected.changed_from_previous_window.sum())
    row = selected.iloc[0]
    fig.suptitle(f'U{unit} · {session} · animal {row.animal} · {row.cell_type} · {row.region}\n'
                 f'{changes} group-label changes across {len(selected)} overlapping windows', fontsize=17, y=.98)
    fig.text(.07, .025, '20-trial windows, step 5; neighboring windows overlap by 15 trials. '
             'Windows require ≥16 eligible trials; ≥2 spikes per included trial.\n'
             'Heatmaps normalize each averaged response separately. Bottom curves average windows within each group; '
             'labels are descriptive, not single-trial states.', fontsize=10)
    path = output / 'neuron_shape_transitions.png'
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f'Saved {path}')
    print(f'{len(selected)} windows; {changes} label changes; '
          f'occupancy {selected.groupby("group").size().to_dict()}')
    print(transitions.groupby(['previous_group', 'group']).size().to_string())
