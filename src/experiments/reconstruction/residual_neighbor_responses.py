"""Compare decoded and observed shapes among residual joint-latent neighbors."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import torch
from omegaconf import OmegaConf


def standardized_shape(curves):
    centered = curves-curves.mean(-1, keepdims=True)
    scale = centered.std(-1, keepdims=True)
    return np.divide(centered, scale, out=np.full_like(centered, np.nan), where=scale > 1e-8)


def correlations(first, second):
    return np.mean(first*second, axis=-1)


def load_responses(source, frame, joint, saved):
    cfg = OmegaConf.create(saved['config'])
    dt = float(cfg.data.response_bin_s)
    factor = round(dt/cfg.data.bin_size_s)
    model = saved['model']
    # These cached joint features are exactly the input to the final linear layer.
    decoded = joint @ model['decoder.4.weight'].numpy().T + model['decoder.4.bias'].numpy()
    raw = np.empty_like(decoded)
    predicted_hz = np.empty_like(decoded)
    for session, rows in frame.groupby('session', sort=False).indices.items():
        units = pd.read_csv(source/'recordings'/session/'units.csv')
        trials = pd.read_csv(source/'recordings'/session/'trials.csv')
        selected = frame.iloc[rows]
        neuron = pd.Index(units.id).get_indexer(selected.unit_id)
        trial = selected.trial_row.to_numpy()
        if (neuron < 0).any(): raise ValueError('Unknown neuron in joint metadata')
        np.testing.assert_array_equal(units.source_unit_row.to_numpy()[neuron], selected.source_unit_row)
        np.testing.assert_array_equal(trials.stored_trial_index.to_numpy()[trial], selected.stored_trial_index)
        with np.load(source/'cache'/f'{session}.npz') as data:
            counts = data['counts'][trial, neuron].astype(np.float32)
            raw[rows] = counts.reshape(len(rows), -1, factor).sum(-1)/dt
            predicted_hz[rows] = decoded[rows]*data['scale_hz'][neuron, None]+data['baseline_hz'][trial, neuron, None]
        np.testing.assert_allclose(raw[rows].mean(-1), selected.firing_rate_hz, rtol=1e-6)
    times = cfg.data.response_start_s+(np.arange(raw.shape[1])+.5)*dt
    return raw, predicted_hz, times, dt


def response_fidelity(observed, reconstructed, anchors, output):
    observed_sd = observed.std(-1)
    predicted_sd = reconstructed.std(-1)
    own_r = correlations(standardized_shape(observed), standardized_shape(reconstructed))
    rows = []
    for group, indices in [('All retained pairs', np.arange(len(observed))), ('Balanced anchors', anchors)]:
        valid = observed_sd[indices] > 1e-8
        selected = indices[valid]
        rows.append(dict(group=group, points=len(indices), valid_shapes=len(selected),
            median_observed_temporal_sd_hz=float(np.median(observed_sd[selected])),
            median_reconstructed_temporal_sd_hz=float(np.median(predicted_sd[selected])),
            median_reconstructed_to_observed_sd_ratio=float(np.median(predicted_sd[selected]/observed_sd[selected])),
            median_own_raw_reconstruction_r=float(np.nanmedian(own_r[selected]))))
    pd.DataFrame(rows).to_csv(output/'response_fidelity.csv', index=False)


def selections(frame, values, anchors, k, cross_session):
    normalized = values/np.linalg.norm(values, axis=1, keepdims=True)
    similarity = normalized[anchors] @ normalized.T
    similarity[np.arange(len(anchors)), anchors] = -np.inf
    if cross_session:
        similarity[frame.session.to_numpy()[anchors, None] == frame.session.to_numpy()[None, :]] = -np.inf
    candidates = np.argpartition(-similarity, k-1, axis=1)[:, :k]
    scores = np.take_along_axis(similarity, candidates, axis=1)
    ordering = np.argsort(-scores, axis=1, kind='stable')
    return np.take_along_axis(candidates, ordering, axis=1), np.take_along_axis(scores, ordering, axis=1)


def plot_examples(frame, example_rows, selected, raw, smooth_raw, smooth_pred, times, output, scope, cfg):
    raw_shape, predicted_shape = standardized_shape(smooth_raw), standardized_shape(smooth_pred)
    fig, axes = plt.subplots(len(example_rows), 2, figsize=(17, 4.4*len(example_rows)), layout='constrained')
    trace_rows, metadata = [], []
    for row, (group, anchor, anchor_index) in enumerate(example_rows):
        indices = np.r_[anchor, selected[anchor_index]]
        labels = []
        for rank, point in enumerate(indices):
            item = frame.iloc[point]
            labels.append(f'{"A" if rank == 0 else rank}  {item.session[5:]} U{item.unit_id} T{item.stored_trial_index} · {item.firing_rate_hz:.1f} Hz')
            metadata.append(dict(example=group, scope=scope, rank=rank, point_index=point, **item.to_dict()))
            trace_rows.append(pd.DataFrame(dict(example=group, scope=scope, rank=rank, time_s=times,
                observed_hz=raw[point], observed_smoothed_hz=smooth_raw[point], reconstructed_smoothed_hz=smooth_pred[point])))
        for col, (shape, title) in enumerate([(raw_shape,'Observed'),(predicted_shape,'Reconstructed')]):
            ax = axes[row, col]
            image = ax.imshow(shape[indices], aspect='auto', interpolation='nearest', cmap='RdBu_r', vmin=-2.5, vmax=2.5,
                              extent=(times[0]-.05, times[-1]+.05, len(indices)-.5, -.5))
            ax.axvline(0, color='#388941', lw=.8); ax.axhline(.5, color='black', lw=.8)
            ax.set(yticks=range(len(indices)), yticklabels=labels if col == 0 else [], xlabel='Time from bout onset (s)')
            r = np.nanmedian(correlations(shape[anchor], shape[indices[1:]]))
            ax.set_title(f'{group.capitalize()}-rate anchor · {title} · median neighbor r = {r:.2f}')
            ax.tick_params(axis='y', labelsize=8)
        if scope == 'Cross-session':
            fig2, grid = plt.subplots(3, 4, figsize=(17, 10), sharex=True, layout='constrained')
            for rank, (ax, point) in enumerate(zip(grid.flat, indices)):
                item = frame.iloc[point]
                ax.step(times, raw[point], where='mid', color='#bfc4ca', lw=.8, label='Observed 100-ms bins')
                ax.plot(times, smooth_raw[point], color='#2477ac', lw=1.6, label='Observed, smoothed')
                ax.plot(times, smooth_pred[point], color='#de822a', lw=1.8, label='Reconstructed, smoothed')
                ax.axvline(0, color='#388941', lw=.8)
                fit = correlations(raw_shape[point], predicted_shape[point])
                ax.set_title(f'{"Anchor" if rank == 0 else f"Neighbor {rank}"} · {item.session} · U{item.unit_id}\n'
                             f'{item.condition} · raw/recon r = {fit:.2f}', fontsize=9)
                ax.spines[['top','right']].set_visible(False)
            handles, names = grid.flat[0].get_legend_handles_labels()
            grid.flat[-1].axis('off'); grid.flat[-1].legend(handles, names, loc='center', frameon=False)
            fig2.supxlabel('Time from bout onset (s)'); fig2.supylabel('Firing rate (Hz; individual panel scales)')
            fig2.suptitle(f'{group.capitalize()}-rate anchor + 10 residual-latent neighbors from other sessions\n'
                          'Original features decoded; Gaussian smoothing σ = 100 ms; no trial averaging', fontsize=15)
            fig2.savefig(output/f'{group}_cross_session_traces.png', dpi=160); plt.close(fig2)
    fig.colorbar(image, ax=axes, shrink=.65, label='Within-curve z-score (shape only)')
    fig.suptitle(f'{scope} residual joint-latent neighbors · observed versus reconstructed shapes\n'
                 'Anchor A + 10 nearest neighbors; identical row order; 100-ms bins, Gaussian σ = 100 ms', fontsize=15)
    fig.savefig(output/f'{scope.lower().replace("-", "_")}_shape_examples.png', dpi=160); plt.close(fig)
    return metadata, trace_rows


def summary_plot(metrics, output):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    stages, colors = ['Random','Original','Residual'], ['#a2aab5','#d28a39','#287fa1']
    for row, scope in enumerate(['Unrestricted','Cross-session']):
        for col, (field, title) in enumerate([('observed_shape_r','Observed shape'), ('reconstructed_shape_r','Reconstructed shape')]):
            ax = axes[row, col]
            for i, (stage, color) in enumerate(zip(stages, colors)):
                data = metrics.loc[(metrics.scope == scope) & (metrics.stage == stage), field].to_numpy()
                data = data[np.isfinite(data)]
                ax.boxplot([data], positions=[i], widths=.5, showfliers=False, patch_artist=True,
                           boxprops={'facecolor': color, 'alpha': .65}, medianprops={'color':'black'})
                ax.text(i, 1.02, f'{np.median(data):.2f}', ha='center')
            ax.axhline(0, color='.7', lw=.8)
            ax.set(xticks=range(3), xticklabels=stages, ylim=(-.8,1.1), ylabel='Median anchor–neighbor Pearson r',
                   title=f'{scope} · {title}')
    fig.suptitle('Do latent neighbors share response shape?\n220 anchors (20 per session); exact 10-NN in 256D cosine space', fontsize=16)
    fig.savefig(output/'neighbor_shape_summary.png', dpi=170); plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    folder = source/'latent_residualization'
    frame = pd.read_csv(folder/'joint_coordinates.csv')
    with np.load(folder/'cache/joint_residuals.npz') as cache:
        original, residual = cache['original'], cache['residual']
    if len(frame) != len(original) or original.shape != residual.shape:
        raise ValueError('Joint latent rows do not match metadata')
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    raw, predicted, times, dt = load_responses(source, frame, original, saved)
    smooth_raw = gaussian_filter1d(raw, cfg.smoothing_ms/1000/dt, axis=-1, mode='reflect')
    smooth_pred = gaussian_filter1d(predicted, cfg.smoothing_ms/1000/dt, axis=-1, mode='reflect')
    observed_shape, pred_shape = standardized_shape(smooth_raw), standardized_shape(smooth_pred)
    unsmoothed_shape = standardized_shape(raw)
    rng = np.random.default_rng(cfg.seed)
    anchors = np.concatenate([rng.choice(rows, cfg.anchors_per_session, replace=False)
                              for rows in frame.groupby('session', sort=True).indices.values()])
    response_fidelity(smooth_raw, smooth_pred, anchors, output)
    # Choose examples by FR strata only, before looking at reconstruction or neighbor quality.
    rate_groups = pd.qcut(frame.iloc[anchors].firing_rate_hz, 3, labels=['low','middle','high'])
    examples = []
    for group in ['low','middle','high']:
        anchor_index = int(rng.choice(np.flatnonzero(rate_groups.to_numpy() == group)))
        examples.append((group, int(anchors[anchor_index]), anchor_index))
    all_pairs, anchor_metrics, example_meta, example_curves = [], [], [], []
    for scope in ['Unrestricted', 'Cross-session']:
        cross = scope == 'Cross-session'
        for stage in ['Random','Original','Residual']:
            if stage == 'Random':
                neighbors = np.stack([rng.choice(np.flatnonzero((frame.session.to_numpy() != frame.session.iloc[a])
                    if cross else (np.arange(len(frame)) != a)), cfg.neighbors, replace=False) for a in anchors])
                scores = np.full(neighbors.shape, np.nan)
            else:
                neighbors, scores = selections(frame, original if stage == 'Original' else residual, anchors, cfg.neighbors, cross)
            a = np.repeat(anchors, cfg.neighbors); n = neighbors.ravel()
            pairs = pd.DataFrame(dict(scope=scope, stage=stage, anchor_index=a, neighbor_index=n,
                rank=np.tile(np.arange(1,cfg.neighbors+1),len(anchors)), cosine_similarity=scores.ravel(),
                observed_shape_r=correlations(observed_shape[a], observed_shape[n]),
                observed_unsmoothed_shape_r=correlations(unsmoothed_shape[a], unsmoothed_shape[n]),
                reconstructed_shape_r=correlations(pred_shape[a], pred_shape[n]),
                neighbor_raw_reconstruction_r=correlations(observed_shape[n],pred_shape[n]),
                same_session=frame.session.to_numpy()[a] == frame.session.to_numpy()[n],
                same_neuron=(frame.session.to_numpy()[a] == frame.session.to_numpy()[n]) & (frame.unit_id.to_numpy()[a] == frame.unit_id.to_numpy()[n]),
                same_trial=(frame.session.to_numpy()[a] == frame.session.to_numpy()[n]) & (frame.trial_row.to_numpy()[a] == frame.trial_row.to_numpy()[n])))
            if (a == n).any() or (cross and pairs.same_session.any()): raise ValueError('Invalid neighbor exclusion')
            all_pairs.append(pairs)
            aggregation = {f:'median' for f in ['observed_shape_r','observed_unsmoothed_shape_r','reconstructed_shape_r','neighbor_raw_reconstruction_r']}
            aggregation.update({f:'mean' for f in ['same_session','same_neuron','same_trial']})
            result = pairs.groupby('anchor_index').agg(aggregation).reset_index().assign(scope=scope,stage=stage)
            anchor_metrics.append(result)
            print(f'{scope}, {stage}: raw r={result.observed_shape_r.median():.3f}, reconstructed r={result.reconstructed_shape_r.median():.3f}', flush=True)
            if stage == 'Residual':
                meta, curves = plot_examples(frame, examples, neighbors, raw, smooth_raw, smooth_pred, times, output, scope, cfg)
                example_meta.extend(meta); example_curves.extend(curves)
    metrics = pd.concat(anchor_metrics, ignore_index=True)
    metrics.to_csv(output/'anchor_metrics.csv', index=False)
    pd.concat(all_pairs, ignore_index=True).to_csv(output/'neighbor_pairs.csv', index=False)
    pd.DataFrame(example_meta).to_csv(output/'example_neighbors.csv', index=False)
    pd.concat(example_curves, ignore_index=True).to_csv(output/'example_curves.csv', index=False)
    numeric = ['observed_shape_r','observed_unsmoothed_shape_r','reconstructed_shape_r','neighbor_raw_reconstruction_r']
    metrics.groupby(['scope','stage'])[numeric].median().to_csv(output/'shape_summary.csv')
    summary_plot(metrics, output)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\n96,373 retained neuron-trial pairs after prior >1-spike filter; all 11 sessions.\n'
        'Neighbor search: exact cosine in full 256D joint features; original or session+rate residuals. No UMAP distances.\n'
        '220 anchors: seeded 20 per session. Same anchors across conditions; 10 neighbors from entire retained pool.\n'
        'Unrestricted excludes self; cross-session excludes all points in anchor session (thus same neuron and trial).\n'
        'Random reference draws from the same eligible pool; no outcome or firing-rate matching.\n'
        'Reconstruction: original post-GELU feature through trained final linear layer in float32; residuals only select neighbors.\n'
        'Undo normalization with each pair baseline and neuron scale. Signed model predictions are not clipped.\n'
        'Observed: raw single-trial counts rebinned to 100ms and divided by exposure. No trial averaging.\n'
        'Shape: both curves smoothed with Gaussian sigma=100ms, reflected edges, then per-curve standardized. Pearson r over 35 bins.\n'
        'Also saved unsmoothed observed correlations. Constant curves yield NaN and are omitted from medians.\n'
        'Summary: median of each anchor\'s median 10 neighbor correlations. Descriptive, repeated neurons/trials, not independent samples.\n'
        'Examples: random low/middle/high FR-tertile anchors, chosen before inspecting response agreement.\n'
        'Saved latents use original fixed masking. Whole-window reconstruction comparisons include visible and masked bins; not held-out accuracy.\n')
    print(f'Saved: {output}', flush=True)
