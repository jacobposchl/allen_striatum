"""Population matrices, recurrence examples, and observed response checks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from src.experiments.reconstruction.temporal_joint_similarity import rolling_similarity, window_matrix


def shape(values):
    centered = values-values.mean(axis=-1, keepdims=True)
    scale = values.std(axis=-1, keepdims=True)
    return np.divide(centered, scale, out=np.full_like(centered, np.nan), where=scale > 1e-8)


def label(units, index):
    unit = units.iloc[index]
    return f'U{unit.id} · {unit.label} · {unit.ccf_acronym}'


def aligned_series(values, mask, a, b, lag):
    length = values.shape[1]
    source = np.arange(length)
    target = source+lag
    inside = (target >= 0) & (target < length)
    target = np.clip(target, 0, length-1)
    valid = inside & mask[a] & mask[b, target]
    return (values[a]*values[b, target]).sum(-1), valid


def make_plots(units, trials, stages, mask, responses, times, metrics, examples, cfg, output):
    colors = ['#a7afb8', '#c27b2b', '#267a9b']
    controlled = stages['Rate + population controlled']
    first = examples.iloc[0]
    start = int(first.start)
    matrices = {name: window_matrix(values, mask, start, cfg) for name, values in stages.items()}
    matrix = matrices['Rate + population controlled']
    distance = 1-np.clip(np.nan_to_num(matrix, nan=0), -1, 1)
    np.fill_diagonal(distance, 0)
    order = leaves_list(linkage(squareform(distance, checks=False), method='average'))
    seeds = np.array([int(first.neuron_a), int(first.neuron_b)])
    available = np.isfinite(matrix[seeds]).sum(0)
    affinity = np.divide(np.nansum(matrix[seeds], axis=0), available,
                         out=np.full(len(units), np.nan), where=available > 0)
    affinity[seeds] = np.inf
    group = np.argsort(-np.nan_to_num(affinity, nan=-np.inf))[:cfg.group_size]
    group_table = units.iloc[group].copy()
    group_table['neuron_row'] = group
    group_table['mean_similarity_to_seed_pair'] = np.nanmean(matrix[seeds][:, group], axis=0)
    group_table.to_csv(output/'example_group.csv', index=False)
    pd.DataFrame(dict(neuron_row=order, unit_id=units.id.to_numpy()[order])).to_csv(output/'matrix_neuron_order.csv', index=False)
    trial_index = trials.stored_trial_index.to_numpy()
    centers = trial_index[:len(trial_index)-cfg.window_trials+1]+(cfg.window_trials-1)/2
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), layout='constrained')
    for ax, (name, values) in zip(axes[0], matrices.items()):
        image = ax.imshow(values[np.ix_(order, order)], cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set(title=name, xlabel='Neuron (same order)', ylabel='Neuron (same order)')
    fig.colorbar(image, ax=axes[0], shrink=.75, label='Mean same-trial cosine')
    for name, color in zip(stages, colors):
        frame = metrics[metrics.stage.eq(name)]
        axes[1, 0].hist(frame.lag, bins=np.arange(-cfg.maximum_lag-.5, cfg.maximum_lag+1.5),
                        histtype='step', linewidth=2, label=name, color=color)
    axes[1, 0].set(xlabel='Lag at best window (original trials)', ylabel='Neuron pairs', title='Does the best match require a lag?')
    axes[1, 0].legend(fontsize=8)
    frame = metrics[metrics.stage.eq('Rate + population controlled')]
    axes[1, 1].scatter(frame.shift_95, frame.peak_similarity, s=3, alpha=.3, color=colors[-1])
    axes[1, 1].plot([-1, 1], [-1, 1], '--', color='.5')
    axes[1, 1].set(xlabel='Shifted scan: 95th percentile', ylabel='Observed best-window cosine',
                   title=f'Shift control · {(frame.shift_q < .05).sum():,} / {len(frame):,} pairs at BH q < .05')
    group_curves = []
    for name, values in stages.items():
        series = []
        for i, a in enumerate(group):
            for b in group[i+1:]:
                similarity, valid = aligned_series(values, mask, a, b, 0)
                series.append(rolling_similarity(similarity, valid, cfg.window_trials, cfg.minimum_valid_trials))
        available = np.isfinite(series).sum(0)
        coherence = np.divide(np.nansum(series, axis=0), available,
                              out=np.full(len(centers), np.nan), where=available > 0)
        group_curves.append(pd.DataFrame(dict(stage=name, center_stored_trial=centers, mean_pair_cosine=coherence)))
        axes[1, 2].plot(centers, coherence, label=name, color=colors[list(stages).index(name)])
    pd.concat(group_curves, ignore_index=True).to_csv(output/'group_coherence.csv', index=False)
    axes[1, 2].axvspan(trial_index[start], trial_index[start+cfg.window_trials-1], color='#83ad79', alpha=.2)
    axes[1, 2].set(xlabel='Original stored trial index', ylabel='Mean pair cosine', title='Selected six-neuron neighborhood over time')
    axes[1, 2].legend(fontsize=8)
    fig.suptitle(f'Joint-latent temporal similarity · {cfg.session} · {len(units)} neurons\n'
                 f'Matrices: selected trials {trial_index[start]}–{trial_index[start+cfg.window_trials-1]}; '
                 f'{cfg.window_trials}-trial windows, ≥{cfg.minimum_valid_trials} valid comparisons', fontsize=17)
    fig.savefig(output/'temporal_similarity_overview.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(examples), 3, figsize=(19, 5*len(examples)), layout='constrained')
    rows = []
    for row_index, example in examples.iterrows():
        a, b, lag, start = (int(example[field]) for field in ['neuron_a', 'neuron_b', 'lag', 'start'])
        examples.loc[row_index, 'start_stored_trial'] = trial_index[start]
        end = start+cfg.window_trials
        similarity = controlled[a] @ controlled[b].T
        similarity[~(mask[a, :, None] & mask[b, None, :])] = np.nan
        extent = [trial_index[0]-.5, trial_index[-1]+.5, trial_index[-1]+.5, trial_index[0]-.5]
        image = axes[row_index, 0].imshow(similarity, extent=extent, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        axes[row_index, 0].plot(trial_index[start:end]+lag, trial_index[start:end], color='#f9d11b', linewidth=2)
        axes[row_index, 0].set(xlabel=f'B: {label(units, b)} · original trial', ylabel=f'A: {label(units, a)} · original trial',
                               title=f'{example.example} · B follows A by {lag:+d} trials')
        for name, values in stages.items():
            series, valid = aligned_series(values, mask, a, b, lag)
            curve = rolling_similarity(series, valid, cfg.window_trials, cfg.minimum_valid_trials)
            axes[row_index, 1].plot(centers, curve, color=colors[list(stages).index(name)], label=name)
        axes[row_index, 1].axhline(example.shift_95, color='k', linestyle=':', label='Controlled shifted scan 95%')
        axes[row_index, 1].axvspan(trial_index[start], trial_index[end-1], color='#83ad79', alpha=.2)
        axes[row_index, 1].set(xlabel='A original trial index (window center)', ylabel='Window mean cosine', ylim=(-.5, 1.04),
            title=f'Controlled scan q = {example.shift_q:.3g} (all windows + lags + pairs)')
        axes[row_index, 1].legend(fontsize=7, loc='lower right')
        valid = mask[a, start:end] & mask[b, start+lag:end+lag]
        comparison = dict(example=example.example, unit_a=units.id.iloc[a], unit_b=units.id.iloc[b], lag=lag,
                          valid_trials=int(valid.sum()))
        for name, color in [('observed', '#277db0'), ('reconstructed', '#dd802b')]:
            first_shapes = shape(responses[name][a, start:end])[valid]
            second_shapes = shape(responses[name][b, start+lag:end+lag])[valid]
            correlations = np.mean(first_shapes*second_shapes, axis=-1)
            comparison[name+'_median_shape_r'] = float(np.nanmedian(correlations))
            all_trials = np.arange(len(trials))
            targets = all_trials+lag
            in_bounds = (targets >= 0) & (targets < len(trials))
            targets = targets.clip(0, len(trials)-1)
            outside = in_bounds & mask[a] & mask[b, targets] & ((all_trials < start) | (all_trials >= end))
            outside_r = np.mean(shape(responses[name][a, outside])*shape(responses[name][b, targets[outside]]), axis=-1)
            comparison[name+'_outside_median_shape_r'] = float(np.nanmedian(outside_r))
            for neuron_shapes, style, letter in [(first_shapes, '-', 'A'), (second_shapes, '--', 'B')]:
                axes[row_index, 2].plot(times, np.nanmean(neuron_shapes, axis=0), linestyle=style, color=color,
                                        label=f'{name.capitalize()} {letter}')
        axes[row_index, 2].axvline(0, color='.6', linewidth=.8)
        axes[row_index, 2].set(xlabel='Time from bout onset (s)', ylabel='Mean within-trial standardized shape',
            title=f'Matched-trial shape r: observed {comparison["observed_median_shape_r"]:.2f}, '
                  f'decoded {comparison["reconstructed_median_shape_r"]:.2f}')
        axes[row_index, 2].legend(fontsize=8)
        rows.append(comparison)
    fig.colorbar(image, ax=axes[:, 0], shrink=.4, label='Controlled cosine; missing pairs white')
    fig.suptitle('Exploratory recurrence examples · yellow segment = selected alignment\n'
                 'Response curves: within-trial standardized shapes, averaged over matched eligible trials', fontsize=17)
    fig.savefig(output/'pair_recurrence_examples.png', dpi=155); plt.close(fig)
    pd.DataFrame(rows).to_csv(output/'example_response_agreement.csv', index=False)

    fig, axes = plt.subplots(len(examples), 2, figsize=(13, 4*len(examples)), layout='constrained')
    local_rows = []
    task_palette = ListedColormap(['#56B4E9', '#0072B2', '#CC79A7', '#D55E00'])
    for row_index, example in examples.iterrows():
        a, b, lag, start = (int(example[field]) for field in ['neuron_a', 'neuron_b', 'lag', 'start'])
        begin = max(0, start-cfg.window_trials)
        end = min(len(trials), start+2*cfg.window_trials)
        local = controlled[a, begin:end] @ controlled[b, begin:end].T
        local[~(mask[a, begin:end, None] & mask[b, None, begin:end])] = np.nan
        image = axes[row_index, 0].imshow(local, cmap='RdBu_r', vmin=-1, vmax=1,
            extent=[trial_index[begin]-.5, trial_index[end-1]+.5, trial_index[end-1]+.5, trial_index[begin]-.5])
        selected_trials = trial_index[start:start+cfg.window_trials]
        axes[row_index, 0].plot(selected_trials+lag, selected_trials, color='#f9d11b', linewidth=2)
        axes[row_index, 0].set(xlabel=f'B: U{units.id.iloc[b]} trial', ylabel=f'A: U{units.id.iloc[a]} trial',
                               title=f'{example.example} · local recurrence')
        scores = []
        for offset in range(-cfg.maximum_lag, cfg.maximum_lag+1):
            similarity, valid = aligned_series(controlled, mask, a, b, offset)
            score = rolling_similarity(similarity, valid, cfg.window_trials, cfg.minimum_valid_trials)[start]
            # Keep the same full, non-wrapping window requirement as the scan.
            if start+offset < 0 or start+offset+cfg.window_trials > len(trials):
                score = np.nan
            scores.append(score)
            local_rows.append(dict(example=example.example, lag=offset, fixed_window_cosine=score))
        ax = axes[row_index, 1]
        ax.plot(range(-cfg.maximum_lag, cfg.maximum_lag+1), scores, 'o-', color=colors[-1])
        ax.axvline(0, color='.6', linestyle=':')
        ax.set(xlabel='Lag: positive means B follows A (original trials)', ylabel='Controlled mean cosine',
               title=f'Same selected window at every lag · chosen {lag:+d}')
        # Show actual task sequences aligned exactly as the selected latent comparison.
        behavior = np.stack([trials.animal_response.to_numpy()[start:start+cfg.window_trials]*2+
                             trials.rewarded.to_numpy()[start:start+cfg.window_trials],
                             trials.animal_response.to_numpy()[start+lag:start+lag+cfg.window_trials]*2+
                             trials.rewarded.to_numpy()[start+lag:start+lag+cfg.window_trials]])
        inset = ax.inset_axes([.08, .8, .86, .15])
        inset.imshow(behavior, aspect='auto', cmap=task_palette, vmin=0, vmax=3)
        inset.set(xticks=[], yticks=[0, 1], yticklabels=['A', 'B'])
        finite = np.asarray(scores)[np.isfinite(scores)]
        if len(finite):
            low, high = finite.min(), finite.max()
            ax.set_ylim(low-.05, high+max(.12, (high-low)*.45))
    fig.colorbar(image, ax=axes[:, 0], shrink=.4, label='Controlled cosine')
    fig.suptitle('Local alignment: narrow diagonal tracks versus broad state blocks\n'
                 'Behavior strips: left omission / reward = light / dark blue; right omission / reward = purple / orange\n'
                 'Lag peaks are exploratory; matching a shifted control does not establish a precise biological delay.', fontsize=12)
    fig.savefig(output/'local_pair_alignments.png', dpi=155); plt.close(fig)
    pd.DataFrame(local_rows).to_csv(output/'example_lag_profiles.csv', index=False)

    start = int(first.start)
    stop = start+cfg.window_trials
    behavior = trials.iloc[start:stop]
    interaction = behavior.animal_response.to_numpy()*2+behavior.rewarded.to_numpy()
    fig, axes = plt.subplots(len(group)+1, 2, figsize=(12, 2.25*len(group)+1.8),
                             gridspec_kw={'height_ratios': [.45]+[1]*len(group)}, layout='constrained')
    palette = ListedColormap(['#56B4E9', '#0072B2', '#CC79A7', '#D55E00'])
    for ax, title in zip(axes[0], ['Observed response shapes', 'Reconstructed response shapes']):
        ax.imshow(interaction[None], aspect='auto', cmap=palette, vmin=0, vmax=3,
                  extent=[trial_index[start]-.5, trial_index[stop-1]+.5, 0, 1])
        ax.set(title=title, xlabel='Original trial index', yticks=[])
    for row_index, neuron in enumerate(group, 1):
        for col, name in enumerate(['observed', 'reconstructed']):
            values = shape(responses[name][neuron, start:stop])
            values[~mask[neuron, start:stop]] = np.nan
            image = axes[row_index, col].imshow(values, aspect='auto', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                extent=[times[0]-.05, times[-1]+.05, trial_index[stop-1]+.5, trial_index[start]-.5])
            axes[row_index, col].axvline(0, color='#444', linewidth=.6)
            axes[row_index, col].set(ylabel=label(units, neuron)+'\nOriginal trial', xlabel='Time from bout onset (s)')
    fig.colorbar(image, ax=axes[1:], shrink=.4, label='Within-trial shape z-score')
    fig.suptitle('Six-neuron neighborhood from the selected transient same-trial pair\n'
                 'Behavior: light blue = left omission; dark blue = left reward; purple = right omission; orange = right reward\n'
                 'White rows: excluded trial or fewer than two spikes. Selected in latent space; observed data are not held out.', fontsize=12)
    fig.savefig(output/'selected_group_response_shapes.png', dpi=155); plt.close(fig)
