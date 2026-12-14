"""Trial-specific learned neuron embeddings colored by locally estimated lick lag."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
import umap

from src.experiments.tuning.lick_timing_clusters import CONDITIONS


def plot_cluster_time(cfg):
    """Pair cluster and recording-time colors for each condition on identical axes."""
    output = Path(cfg.output) / 'trial_level'
    original = pd.read_csv(output / 'trial_neuron_umap_coordinates.csv')
    membership = pd.read_csv(Path(cfg.timing_source) / 'cluster_membership.csv')
    frame = original.merge(membership[['condition', 'unit_id', 'unit_index', 'cluster']],
                           on=['condition', 'unit_id', 'unit_index'], how='left', validate='many_to_one')
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], original[['umap_1', 'umap_2']])
    assert frame.cluster.gt(0).all() and frame.cue_window_spike_count.gt(0).all()
    upper = float(np.ceil(frame.cue_time_s.max() / 60 / 15) * 15)
    norm, palette = Normalize(vmin=0, vmax=upper), plt.get_cmap('tab10')
    fig, axes = plt.subplots(4, 2, figsize=(13, 18))
    rng = np.random.default_rng(cfg.seed)
    for row, condition in enumerate(CONDITIONS):
        part = frame.loc[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        left, right = axes[row]
        colors = palette((part.cluster.to_numpy().astype(int) - 1) % 10)
        left.scatter(part.umap_1, part.umap_2, c=colors, s=3, alpha=.8, linewidths=0)
        right.scatter(part.umap_1, part.umap_2, c=part.cue_time_s / 60, cmap='viridis', norm=norm,
                      s=3, alpha=.8, linewidths=0)
        left.legend(handles=[Line2D([], [], marker='o', linestyle='', color=palette((int(k)-1) % 10),
                                    label=f'C{int(k)} · {group.unit_id.nunique()} units')
                             for k, group in part.groupby('cluster')], frameon=False, fontsize=10)
        limits = (left.get_xlim(), left.get_ylim())
        for ax, name in zip((left, right), ('Lick-timing cluster', 'Recording time')):
            ax.set(xlim=limits[0], ylim=limits[1], xticks=[], yticks=[],
                   title=f'{condition.replace("_", " · ").upper()} — {name}', xlabel='UMAP 1')
            ax.spines[['top', 'right']].set_visible(False)
        left.set_ylabel('UMAP 2')
    fig.suptitle('Time-varying learned neuron embeddings · cluster and time', fontsize=17)
    fig.tight_layout(rect=(0, .04, .9, .97))
    cax = fig.add_axes([.92, .25, .015, .5])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='viridis'), cax=cax,
                 ticks=np.arange(0, upper+1, 15), label='Recording time at trial cue (min)')
    fig.text(.07, .015, 'Paired panels use identical points, coordinates, axis limits, and drawing order. Zero-spike cue windows excluded.\n'
             'One point = unit × trial. Cluster labels are assigned per unit and condition; time uses a shared scale across all rows.', fontsize=10)
    fig.savefig(output / 'trial_neuron_umap_cluster_and_time.png', dpi=180)
    plt.close(fig)
    print(f'Paired cluster and recording-time views for {len(frame):,} saved points.')


def plot_recording_time(cfg):
    """Color saved active-window coordinates by trial cue time in the recording."""
    output = Path(cfg.output) / 'trial_level'
    frame = pd.read_csv(output / 'trial_neuron_umap_coordinates.csv')
    assert frame.cue_window_spike_count.gt(0).all()
    minutes = frame.cue_time_s / 60
    assert np.isfinite(minutes).all() and minutes.ge(0).all()
    upper = float(np.ceil(minutes.max() / 15) * 15)
    norm = Normalize(vmin=0, vmax=upper)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    rng = np.random.default_rng(cfg.seed)
    for condition, ax in zip(CONDITIONS, axes.ravel()):
        part = frame.loc[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        ax.scatter(part.umap_1, part.umap_2, c=part.cue_time_s / 60, cmap='viridis', norm=norm,
                   s=3, alpha=.8, linewidths=0)
        ax.set(title=f'{condition.replace("_", " · ").upper()}\n{len(part):,} unit–trial points',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Time-varying learned neuron embeddings · recording time', fontsize=16)
    fig.tight_layout(rect=(0, .08, .88, .94))
    cax = fig.add_axes([.9, .25, .018, .5])
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='viridis'), cax=cax,
                 ticks=np.arange(0, upper + 1, 15), label='Recording time at trial cue (min)')
    fig.text(.07, .025, 'Same UMAP coordinates and unit–trial points; zero-spike cue windows excluded.\n'
             'Color = trial go-cue time relative to recording origin; shared time scale across panels. Drawing order randomized.', fontsize=10)
    fig.savefig(output / 'trial_neuron_umap_by_recording_time.png', dpi=180)
    plt.close(fig)
    print(f'Recolored {len(frame):,} saved points by recording time; shared scale 0–{upper:g} min.')


def plot_clusters(cfg):
    """Color existing trial-level coordinates by condition-specific timing groups."""
    output = Path(cfg.output) / 'trial_level'
    original = pd.read_csv(output / 'trial_neuron_umap_coordinates.csv')
    membership = pd.read_csv(Path(cfg.timing_source) / 'cluster_membership.csv')
    frame = original.merge(membership[['condition', 'unit_id', 'unit_index', 'cluster']],
                           on=['condition', 'unit_id', 'unit_index'], how='left', validate='many_to_one')
    assert len(frame) == len(original) and frame.cluster.notna().all() and frame.cluster.gt(0).all()
    np.testing.assert_array_equal(frame[['umap_1', 'umap_2']], original[['umap_1', 'umap_2']])
    assert frame.cue_window_spike_count.gt(0).all()
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    palette = plt.get_cmap('tab10')
    rng = np.random.default_rng(cfg.seed)
    for condition, ax in zip(CONDITIONS, axes.ravel()):
        part = frame.loc[frame.condition.eq(condition)]
        part = part.iloc[rng.permutation(len(part))]
        colors = palette((part.cluster.to_numpy().astype(int) - 1) % 10)
        ax.scatter(part.umap_1, part.umap_2, c=colors, s=3, alpha=.75, linewidths=0)
        handles = [Line2D([], [], marker='o', linestyle='', color=palette((int(k)-1) % 10),
                          label=f'C{int(k)} · {group.unit_id.nunique()} units · {len(group):,} points')
                   for k, group in part.groupby('cluster')]
        ax.legend(handles=handles, frameon=False, fontsize=9, markerscale=.8)
        ax.set(title=condition.replace('_', ' · ').upper(), xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Time-varying learned neuron embeddings · lick-timing clusters', fontsize=16)
    fig.tight_layout(rect=(0, .085, 1, .94))
    fig.text(.07, .025, 'Same UMAP coordinates; zero-spike cue windows excluded. One point = one unit on one trial.\n'
             'Colors are the existing 5-min lick-timing trajectory clusters, assigned per unit and condition; no new clustering or UMAP fit.\n'
             'All trials of a unit share its condition-specific cluster color. Cluster numbers are independent across panels.', fontsize=9)
    fig.savefig(output / 'trial_neuron_umap_by_timing_cluster.png', dpi=180)
    plt.close(fig)
    print(f'Validated cluster labels and unchanged coordinates for {len(frame):,} points.')


def plot_peak_association(cfg):
    """Render local peak timing and signed correlation on the saved active-window UMAPs."""
    output, timing = Path(cfg.output) / 'trial_level', Path(cfg.timing_source)
    frame = pd.read_csv(output / 'trial_neuron_umap_coordinates.csv')
    units = pd.read_csv(timing / 'units.csv')
    assert frame.cue_window_spike_count.gt(0).all()
    np.testing.assert_array_equal(frame.unit_id.to_numpy(), units.iloc[frame.unit_index].id.to_numpy())
    with np.load(timing / 'cache/profiles.npz') as data:
        for c, condition in enumerate(CONDITIONS):
            mask = frame.condition.eq(condition)
            part = frame.loc[mask]
            np.testing.assert_allclose(part.peak_lag_s, data['lag'][c, part.unit_index, part.lag_window])
            frame.loc[mask, 'peak_correlation_r'] = data['signed_r'][c, part.unit_index, part.lag_window]
    assert np.isfinite(frame.peak_correlation_r).all()
    assert frame.peak_correlation_r.abs().ge(.15 - 1e-7).all()
    for field, title, filename, norm, ticks, explanation in [
        ('peak_lag_s', 'Local peak lick lag', 'trial_neuron_umap_by_local_peak_lag.png',
         SymLogNorm(linthresh=.05,vmin=-1,vmax=1,base=10), [-1,-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1],
         'Blue = neural lead; red = neural follow. Color scale is symmetric log, linear within ±50 ms.'),
        ('peak_correlation_r', 'Correlation at the peak lick lag', 'trial_neuron_umap_by_peak_correlation.png',
         Normalize(vmin=-1,vmax=1), [-1,-.5,0,.5,1],
         'Blue = negative correlation; red = positive correlation. This color represents correlation sign/strength, not timing.')]:
        fig, axes = plt.subplots(2,2,figsize=(12,10))
        rng = np.random.default_rng(cfg.seed)
        for condition, ax in zip(CONDITIONS,axes.ravel()):
            part = frame.loc[frame.condition.eq(condition)]
            part = part.iloc[rng.permutation(len(part))]
            ax.scatter(part.umap_1,part.umap_2,c=part[field],cmap='RdBu_r',norm=norm,
                       s=3,alpha=.75,linewidths=0)
            ax.set(title=f'{condition.replace("_"," · ").upper()}\n{len(part):,} unit–trial points',
                   xlabel='UMAP 1',ylabel='UMAP 2',xticks=[],yticks=[])
            ax.spines[['top','right']].set_visible(False)
        fig.suptitle('Time-varying learned neuron embeddings · '+title.lower(),fontsize=15)
        fig.tight_layout(rect=(0,.1,.88,.94))
        cax = fig.add_axes([.9,.25,.018,.5])
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm,cmap='RdBu_r'),cax=cax,ticks=ticks,
                           label='Peak lag (s)' if field=='peak_lag_s' else 'Adjusted Pearson r at largest |r|')
        bar.ax.set_yticklabels([f'{v:g}' for v in ticks])
        fig.text(.07,.025,'One point = one unit on one trial; learned embeddings averaged only within the −1 to +1 s cue window.\n'
                 'Zero-spike windows excluded. Same saved UMAP coordinates; colors use the nearest-center valid local 5-min estimate.\n'+explanation,fontsize=9)
        fig.savefig(output/filename,dpi=180)
        plt.close(fig)
    frame.to_csv(output/'trial_neuron_peak_association.csv',index=False)
    print(f'Validated and recolored {len(frame):,} saved points by local peak lag and signed peak correlation.')


def run(cfg):
    source, timing = Path(cfg.source), Path(cfg.timing_source)
    output = Path(cfg.output) / 'trial_level'
    output.mkdir(exist_ok=True)
    units = pd.read_csv(source / 'units.csv')
    timing_units = pd.read_csv(timing / 'units.csv')
    trials = pd.read_csv(source / 'trials.csv')
    # Preserve the exact neuron cohorts in the preceding session-average figure.
    cohort = pd.read_csv(Path(cfg.output) / 'neuron_umap_coordinates.csv')
    with np.load(source / 'cache/trained_full.npz') as cache:
        embeddings = cache['embedding'].astype(np.float32)
        np.testing.assert_array_equal(cache['unit_indices'], np.arange(len(units)))
    with np.load(source / 'cache/behavior_controls.npz') as cache:
        phase_counts = cache['rates']
    assert phase_counts.shape == (len(trials), 2, len(units))
    assert np.isfinite(phase_counts).all() and (phase_counts >= 0).all()
    spike_counts = phase_counts.sum(axis=1)
    with np.load(timing / 'cache/profiles.npz') as cache:
        lags, starts, stops = cache['lag'], cache['starts'], cache['stops']
    centers = (starts + stops) / 2
    times = trials.goCue_start_time.to_numpy()
    nearest = np.abs(times[:, None] - centers).argmin(axis=1)
    inside = (times >= starts[nearest]) & (times < stops[nearest])
    lookup = pd.Series(np.arange(len(units)), index=units.global_unit_id)
    model_rows = lookup.loc[timing_units.global_unit_id].to_numpy()
    np.testing.assert_array_equal(units.iloc[model_rows].id.to_numpy(), timing_units.id.to_numpy())
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    assert np.isfinite(embeddings).all() and (norms > 0).all()
    # Average only the two cue phases WITHIN each trial, never across trials.
    embeddings = (embeddings / norms).mean(axis=1)
    assert embeddings.shape == (len(trials), len(units), 128)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    norm = SymLogNorm(linthresh=.05, vmin=-1, vmax=1, base=10)
    frames, support = [], []
    rng = np.random.default_rng(cfg.seed)
    for c, (condition, ax) in enumerate(zip(CONDITIONS, axes.ravel())):
        side = 0 if condition.startswith('left') else 1
        reward = int(condition.endswith('_reward'))
        trial_rows = np.flatnonzero(trials.animal_response.eq(side) & trials.rewarded.eq(reward))
        part = cohort.loc[cohort.condition.eq(condition)]
        unit_rows = part.unit_index.to_numpy()
        local_lags = lags[c, unit_rows[:, None], nearest[trial_rows][None, :]].T
        valid = np.isfinite(local_lags) & inside[trial_rows, None]
        local_counts = spike_counts[trial_rows[:, None], model_rows[unit_rows][None, :]]
        zero_spike_points = int(np.sum(valid & (local_counts == 0)))
        valid &= local_counts > 0
        ti, ui = np.where(valid)
        actual_trials, actual_units = trial_rows[ti], unit_rows[ui]
        vectors = embeddings[actual_trials, model_rows[actual_units]]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        assert np.isfinite(vectors).all() and len(vectors) > cfg.neighbors
        print(f'{condition}: fitting {len(vectors)} trial × unit points', flush=True)
        coordinates = umap.UMAP(n_neighbors=cfg.neighbors, min_dist=cfg.min_dist, metric='cosine',
                                random_state=cfg.seed, n_jobs=1).fit_transform(vectors)
        values = local_lags[ti, ui]
        frame = pd.DataFrame(dict(condition=condition, unit_index=actual_units,
                                  unit_id=timing_units.id.to_numpy()[actual_units],
                                  stored_trial_index=trials.stored_trial_index.to_numpy()[actual_trials],
                                  cue_time_s=times[actual_trials], lag_window=nearest[actual_trials],
                                  lag_window_center_s=centers[nearest[actual_trials]],
                                  peak_lag_s=values, cue_window_spike_count=local_counts[ti, ui],
                                  umap_1=coordinates[:, 0], umap_2=coordinates[:, 1]))
        frames.append(frame)
        support.append(dict(condition=condition, candidate_points=int(valid.size), plotted_points=len(frame),
                            omitted_points=int(valid.size-len(frame)), zero_spike_points_removed=zero_spike_points,
                            units=frame.unit_id.nunique(),
                            trials=frame.stored_trial_index.nunique()))
        # Random drawing order avoids painting the last trial or lag on top everywhere.
        order = rng.permutation(len(frame))
        im = ax.scatter(coordinates[order, 0], coordinates[order, 1], c=values[order], cmap='RdBu_r', norm=norm,
                        s=3, alpha=.7, linewidths=0, rasterized=True)
        ax.set(title=f'{condition.replace("_", " · ").upper()}\n{len(frame):,} points · {frame.unit_id.nunique()} units · {frame.stored_trial_index.nunique()} trials',
               xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Time-varying neuron embeddings · zero-spike cue windows excluded', fontsize=16)
    fig.tight_layout(rect=(0, .10, .88, .94))
    cax = fig.add_axes([.9, .25, .018, .5])
    ticks = [-1, -.5, -.2, -.1, -.05, 0, .05, .1, .2, .5, 1]
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cax, ticks=ticks,
                       label='Local peak lag (s) · symmetric log colors')
    bar.ax.set_yticklabels([f'{v:g}' for v in ticks])
    fig.text(.07, .025, 'One point = one unit on one trial; average of its pre/post-cue embeddings within that trial only (−1 to +1 s).\n'
             'Color = peak lag in the nearest-center 5-min window of the same trial condition; undefined local lags omitted.\n'
             'Only unit–trial points with ≥1 spike in −1 to +1 s. UMAPs refit. Blue = neural lead; red = neural follow; lag remains 5-min resolved.', fontsize=9)
    fig.savefig(output / 'trial_neuron_umap_by_local_peak_lag.png', dpi=180)
    plt.close(fig)
    pd.concat(frames, ignore_index=True).to_csv(output / 'trial_neuron_umap_coordinates.csv', index=False)
    pd.DataFrame(support).to_csv(output / 'point_support.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    print(pd.DataFrame(support).to_string(index=False), flush=True)
