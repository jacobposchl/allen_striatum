"""Remove session offsets and smooth rate effects from reconstruction latents."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import SplineTransformer
from umap import UMAP

from src.experiments.reconstruction.latent_activity_analysis import activity_tables
from src.experiments.reconstruction.shared_latent_maps import extract, plot_metadata


def residualize(values, sessions, rates, knots):
    values = np.asarray(values, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Latents and nonnegative firing rates must be finite')
    levels = np.unique(sessions)
    indicators = (np.asarray(sessions)[:, None] == levels).astype(float)
    spline = SplineTransformer(n_knots=knots, degree=3, knots='quantile',
                              include_bias=False, extrapolation='linear')
    basis = spline.fit_transform(np.log1p(rates)[:, None])
    design = np.column_stack((indicators, basis))
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    residual = values-design @ coefficients
    error = float(np.abs(design.T @ residual).max()/len(values))
    means = max(np.abs(residual[np.asarray(sessions) == level].mean(0)).max() for level in levels)
    np.testing.assert_allclose(design.T @ residual/len(values), 0, atol=1e-9)
    np.testing.assert_allclose(means, 0, atol=1e-9)
    if (np.linalg.norm(residual, axis=1) < 1e-10).any():
        raise ValueError('Zero residual vectors cannot be used for cosine geometry')
    centered = values-values.mean(0)
    removed = 1-float(np.square(residual).sum()/np.square(centered).sum())
    session_residual = values-indicators @ np.linalg.lstsq(indicators, values, rcond=None)[0]
    summary = dict(points=len(values), dimensions=values.shape[1], design_rank=rank,
                   variance_removed=removed, residual_session_mean_max=means,
                   design_inner_product_per_point_max=error)
    fit = dict(coefficients=coefficients, session_levels=levels.astype(str),
               spline_knots=spline.bsplines_[0].t, spline_degree=3)
    return residual.astype(np.float32), session_residual.astype(np.float32), summary, fit


def neighbor_metrics(frame, stages, cfg, name):
    rng = np.random.default_rng(cfg.seed)
    rows = np.sort(rng.choice(len(frame), min(len(frame), cfg.neighbor_max_points), replace=False))
    metadata = frame.iloc[rows]
    fields = [f for f in ['session', 'animal', 'cell_type', 'outcome', 'choice', 'interaction', 'region'] if f in frame]
    results = []
    for stage, values in stages.items():
        subset = values[rows]
        # Passing no query array explicitly excludes each point itself.
        neighbors = NearestNeighbors(n_neighbors=cfg.neighbor_k, metric='cosine', n_jobs=cfg.cpu_threads)
        indices = neighbors.fit(subset).kneighbors(return_distance=False)
        for field in fields:
            labels = metadata[field].astype(str).to_numpy()
            counts = metadata[field].value_counts().to_numpy()
            chance = float((counts*(counts-1)).sum()/(len(rows)*(len(rows)-1)))
            results.append(dict(space=name, stage=stage, grouping=field, points=len(rows),
                                k=cfg.neighbor_k, same_fraction=float((labels[indices] == labels[:, None]).mean()),
                                random_fraction=chance))
    return results


def comparison_plot(frames, output, summaries, seed):
    fig, axes = plt.subplots(3, 2, figsize=(15, 16))
    for row, (name, frame) in enumerate(frames.items()):
        palette = dict(zip(sorted(frame.session.unique()), plt.get_cmap('tab20').colors))
        order = np.random.default_rng(seed).permutation(len(frame))
        colors = frame.iloc[order].session.map(palette)
        size = 8 if len(frame) < 2000 else (3 if len(frame) < 10000 else .6)
        for col, prefix in enumerate(['original_', '']):
            axes[row, col].scatter(frame.iloc[order][prefix+'umap_1'], frame.iloc[order][prefix+'umap_2'],
                                   c=colors, s=size, alpha=.65, linewidths=0)
            axes[row, col].set(title=f'{name.capitalize()} · ' + ('original' if col == 0 else 'session + rate residual'),
                               xticks=[], yticks=[], xlabel='UMAP 1', ylabel='UMAP 2')
            axes[row, col].spines[['top', 'right']].set_visible(False)
        removed = summaries.loc[summaries.space.eq(name), 'variance_removed'].iloc[0]
        axes[row, 1].text(.02, .02, f'{removed:.1%} of centered latent variance removed', transform=axes[row, 1].transAxes)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker='o', linestyle='', label=s) for s,c in palette.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955), ncol=6, frameon=False)
    fig.suptitle('Session structure before and after residualization', fontsize=20, weight='bold', y=.985)
    fig.text(.05, .02, 'Colors: session. Residual UMAPs are independently refitted; orientation and scale are arbitrary.\n'
             'Joint: same retained neuron–trial points; original coordinates come from the previous unfiltered fit.\n'
             'Session offsets + shared cubic spline of log(1 + firing rate), fitted jointly in the full latent space.', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .92))
    fig.savefig(output/'before_after_session_umaps.png', dpi=160, facecolor='white'); plt.close(fig)


def run(cfg):
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output/'config.yaml')
    torch.set_num_threads(cfg.cpu_threads)
    torch.set_float32_matmul_precision('high')
    saved = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
    if saved['smoke'] or saved['epoch'] != saved['config']['epochs']:
        raise ValueError('Expected a completed production checkpoint')
    train_cfg = OmegaConf.create(saved['config'])
    neuron, trial, identities, states, _ = activity_tables(source, train_cfg)
    maps = source/'joint_neuron_latent_maps'
    task = pd.read_csv(maps/'trial_umap_task_coordinates.csv', dtype={'animal': str})
    keys = ['session', 'trial_row', 'stored_trial_index']
    trial = trial.merge(task[keys+['animal', 'outcome', 'choice', 'interaction']], on=keys,
                        sort=False, validate='one_to_one')
    neurons_extracted, identity_check, joint, hidden, _ = extract(cfg, saved)
    np.testing.assert_array_equal(identities, identity_check)
    pd.testing.assert_frame_equal(neuron[['session','unit_id']].reset_index(drop=True),
                                  neurons_extracted[['session','unit_id']].reset_index(drop=True))
    old_joint = pd.read_csv(maps/'joint_umap_coordinates.csv')
    pair_keys = ['session', 'unit_id', 'source_unit_row', 'trial_row', 'stored_trial_index']
    pd.testing.assert_frame_equal(joint[pair_keys], old_joint[pair_keys])
    joint[['umap_1', 'umap_2']] = old_joint[['umap_1', 'umap_2']]
    joint = joint.merge(task[keys+['outcome','choice','interaction','population_rate_hz']],
                        on=keys, sort=False, validate='many_to_one')
    duration = train_cfg.data.response_stop_s-train_cfg.data.response_start_s
    spikes = np.rint(joint.firing_rate_hz.to_numpy()*duration)
    cutoff = np.percentile(spikes, cfg.joint_spike_percentile)
    keep = spikes > cutoff
    joint, hidden = joint.loc[keep].reset_index(drop=True), hidden[keep]
    expected = pd.read_csv(source/'latent_activity_analysis'/'joint_filtered_coordinates.csv')
    pd.testing.assert_frame_equal(joint[pair_keys], expected[pair_keys])
    print(f'Joint spike filter: > {cutoff:g} spikes, {len(joint):,} retained', flush=True)
    frames, summaries, metrics = {}, [], []
    cache = output/'cache'; cache.mkdir()
    for name, frame, values, rate_field in [('trial', trial, states, 'population_rate_hz'),
            ('neuron', neuron, identities, 'firing_rate_hz'), ('joint', joint, hidden, 'firing_rate_hz')]:
        print(f'Residualizing {name}: {values.shape}', flush=True)
        frame.animal = frame.animal.astype(str)
        residual, session_only, summary, fit = residualize(values, frame.session.to_numpy(), frame[rate_field], cfg.spline_knots)
        summary['space'] = name
        summaries.append(summary)
        np.savez_compressed(cache/f'{name}_residuals.npz', original=values, residual=residual, **fit)
        stages = {'Original': values, 'Centered': values-values.mean(0), 'Session only': session_only,
                  'Session + rate': residual}
        metrics.extend(neighbor_metrics(frame, stages, cfg, name))
        pd.DataFrame(metrics).to_csv(output/'neighbor_metrics.csv', index=False)
        umap_values = residual
        if name == 'joint':
            pca = PCA(n_components=cfg.joint_pca_dimensions, svd_solver='randomized', random_state=cfg.seed)
            umap_values = pca.fit_transform(residual)
            summary['umap_pca_variance_retained'] = pca.explained_variance_ratio_.sum()
        else:
            summary['umap_pca_variance_retained'] = 1.
        print(f'Fitting {name} residual UMAP; removed {summary["variance_removed"]:.1%} of variance', flush=True)
        xy = UMAP(n_neighbors=cfg.umap.neighbors, min_dist=cfg.umap.min_dist, metric='cosine',
                  n_epochs=cfg.umap.epochs, random_state=cfg.seed, n_jobs=1).fit_transform(umap_values)
        if not np.isfinite(xy).all(): raise ValueError('Nonfinite residual UMAP')
        frame = frame.rename(columns={'umap_1': 'original_umap_1', 'umap_2': 'original_umap_2'})
        frame[['umap_1', 'umap_2']] = xy
        frame.to_csv(output/f'{name}_coordinates.csv', index=False)
        frames[name] = frame
        note = (f'Session offsets + cubic log(1 + FR) spline, jointly regressed from {values.shape[1]}D latents; '
                f'{summary["variance_removed"]:.1%} centered variance removed.\n'
                'UMAP refitted on residuals. Covariance/nonlinear session differences can remain. No model retraining.')
        categories = [('animal','Animal'),('session','Session'),('outcome','Outcome')] if name == 'trial' else None
        plot_metadata(frame, output/f'{name}_residual_metadata.png', f'{name.capitalize()} latents · session and firing-rate residuals',
                      note, 'Population firing rate' if name == 'trial' else 'Neuron firing rate', cfg.seed,
                      categories=categories, rate_field=rate_field)
        if name in ['trial', 'joint']:
            plot_metadata(frame, output/f'{name}_residual_task.png', f'{name.capitalize()} residual latents · task labels', note,
                          'Population firing rate', cfg.seed, rate_field='population_rate_hz',
                          categories=[('outcome','Outcome'),('choice','Choice'),('interaction','Choice × outcome')])
        pd.DataFrame(summaries).to_csv(output/'regression_summary.csv', index=False)
    comparison_plot(frames, output, pd.DataFrame(summaries), cfg.seed)
    (output/'methods.txt').write_text(
        f'Source: {source.resolve()}\nEpoch: {saved["epoch"]}. No retraining. All 11 sessions, including April 8.\n'
        f'OLS in original latent dimensions: one indicator per session + shared cubic spline of log1p(FR), {cfg.spline_knots} quantile knots.\n'
        'Fits use all retained points as an in-sample geometry diagnostic, not a held-out prediction experiment.\n'
        'Trial FR: mean spikes/sec/neuron over the 3.5s bout window. Neuron FR: all complete 20s context windows.\n'
        'Joint FR: that neuron in that 3.5s trial window. Joint vectors are 256D post-GELU features before final linear.\n'
        f'Joint filter: exclude <= {cutoff:g} spikes (5th percentile including ties); {len(joint)} retained from {len(keep)} sampled pairs.\n'
        'Separate residualization per latent space; no per-session whitening or variance rescaling.\n'
        'Coefficients, spline knot vector, original and residual latents are in cache; rows match coordinate CSVs.\n'
        f'Cosine {cfg.neighbor_k}-NN in full latent dimensions, self excluded; all neurons/trials, fixed random {cfg.neighbor_max_points}-point joint subset.\n'
        'The same neighbor subset is used across stages. Centered stage isolates cosine changes caused by global centering.\n'
        'Random reference accounts for label group sizes. Joint neighbor statistics are descriptive and include repeated neurons/trials.\n'
        f'Residual UMAP: cosine, {cfg.umap.neighbors} neighbors, min_dist {cfg.umap.min_dist}, seed {cfg.seed}; joint uses {cfg.joint_pca_dimensions} unwhitened residual PCs.\n'
        'Session means and fitted rate effects are removed, not all session/rate information. Biological differences correlated with nuisance variables can also be removed.\n')
    print(pd.DataFrame(metrics).query('grouping == "session"').to_string(index=False), flush=True)
    print(f'Saved: {output}', flush=True)
