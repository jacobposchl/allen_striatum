"""Within-condition/time-bin centering isolates trial-to-trial modulation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


CONDITIONS = ('left_reward', 'right_reward', 'left_omission', 'right_omission')
MIN_TRIALS_PER_BIN = 5
MIN_TRIALS_PER_NEURON = 20


def centered_moments(observed, predicted, mask):
    """Return pooled covariance and sums of squares after centering each time bin."""
    count = mask.sum(0)
    valid = mask & (count >= MIN_TRIALS_PER_BIN)[None]
    divisor = np.maximum(valid.sum(0), 1)
    obs_mean = np.where(valid, observed, 0).sum(0) / divisor
    pred_mean = np.where(valid, predicted, 0).sum(0) / divisor
    obs = np.where(valid, observed - obs_mean, 0)
    pred = np.where(valid, predicted - pred_mean, 0)
    moments = np.array([(obs * pred).sum(), (obs * obs).sum(), (pred * pred).sum()])
    return moments, valid


def correlation(moments):
    covariance, obs_ss, pred_ss = moments
    if obs_ss <= 1e-12 or pred_ss <= 1e-12:
        return np.nan
    return float(np.clip(covariance / np.sqrt(obs_ss * pred_ss), -1, 1))


def score_neurons(data, predictions):
    held = data['held']
    trials, units = data['trials'].iloc[held], data['units']
    observed = data['bin_counts'][held].astype(float)
    predicted = {model: (predictions[model][held].astype(float) * data['scale'][None, :, None]
                        + data['baseline'][held, :, None]) * .1
                 for model in ('behavior', 'reconstruction')}
    mask = data['hidden'][held] & (observed.sum(-1) > 5)[..., None]
    rows, condition_rows = [], []
    for n, unit in enumerate(units.itertuples()):
        totals = {model: np.zeros(3) for model in predicted}
        contributed_trials = contributed_bins = supported_cells = supported_conditions = 0
        for condition in CONDITIONS:
            t = trials.condition.eq(condition).to_numpy()
            local = {}
            for model in predicted:
                moments, valid = centered_moments(observed[t, n], predicted[model][t, n], mask[t, n])
                totals[model] += moments
                local[model] = correlation(moments)
            trials_used = int(valid.any(-1).sum())
            cells = int(valid.any(0).sum())
            condition_rows.append(dict(unit_id=unit.id, condition=condition, glm_r=local['behavior'],
                reconstruction_r=local['reconstruction'], delta_r=local['reconstruction'] - local['behavior'],
                contributing_trials=trials_used, scored_bins=int(valid.sum()), supported_time_bins=cells))
            contributed_trials += trials_used
            contributed_bins += int(valid.sum())
            supported_cells += cells
            supported_conditions += int(cells > 0)
        glm_r, recon_r = correlation(totals['behavior']), correlation(totals['reconstruction'])
        status = 'ranked'
        if contributed_trials < MIN_TRIALS_PER_NEURON:
            status = 'insufficient data'
        elif not np.isfinite([glm_r, recon_r]).all():
            status = 'undefined correlation'
        rows.append(dict(unit_id=unit.id, region=unit.ccf_acronym, cell_type=unit.label,
            glm_r=glm_r, reconstruction_r=recon_r, delta_r=recon_r - glm_r,
            status=status, contributing_trials=contributed_trials, scored_bins=contributed_bins,
            supported_cells=supported_cells, supported_conditions=supported_conditions,
            glm_modulation_sd_ratio=np.sqrt(totals['behavior'][2] / totals['behavior'][1]) if totals['behavior'][1] > 1e-12 else np.nan,
            reconstruction_modulation_sd_ratio=np.sqrt(totals['reconstruction'][2] / totals['reconstruction'][1]) if totals['reconstruction'][1] > 1e-12 else np.nan))
    scores = pd.DataFrame(rows)
    scores['rankable'] = scores.status.eq('ranked')
    scores = scores.sort_values(['rankable', 'delta_r', 'unit_id'], ascending=[False, False, True], na_position='last').reset_index(drop=True)
    scores['rank'] = pd.Series(pd.NA, index=scores.index, dtype='Int64')
    scores.loc[scores.rankable, 'rank'] = np.arange(1, scores.rankable.sum() + 1)
    scores['image'] = scores.unit_id.map(lambda unit: f'plots/modulation_unit_{unit}.png')
    return scores, pd.DataFrame(condition_rows)


def render_unit(payload):
    from src.experiments.reconstruction.glm_neuron_heatmaps import plot_neuron
    cfg = payload.pop('display_cfg')
    selection = SimpleNamespace(unit_id=int(payload['units'].iloc[0].id), category='modulation',
                                glm=np.nan, reconstruction=np.nan, pairs=0)
    data = dict(trials=payload['trials'], units=payload['units'], bin_counts=payload['counts'],
                baseline=payload['baseline'], scale=payload['scale'])
    name, _ = plot_neuron(data, payload['predictions'], payload['pairs'], selection,
                          Path(cfg['output']), cfg['dpi'], payload['correlations'])
    return name


def plot_modulation_scatter(scores, output):
    """Compare both models using the existing shared eligibility criteria."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    eligible = scores[scores.status.eq('ranked')].copy()
    eligible = eligible[np.isfinite(eligible[['glm_r', 'reconstruction_r']]).all(axis=1)]
    if eligible.empty:
        raise ValueError('No neurons have sufficient data and defined correlations.')
    values = eligible[['glm_r', 'reconstruction_r']].to_numpy()
    lower = max(-1, np.floor((min(0, values.min()) - .04) * 10) / 10)
    upper = min(1, np.ceil((values.max() + .04) * 10) / 10)
    wins = int((eligible.reconstruction_r > eligible.glm_r).sum())
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.subplots_adjust(left=.14, right=.95, bottom=.10, top=.85)
    ax.plot([lower, upper], [lower, upper], '--', color='.45', linewidth=1.3, zorder=1)
    ax.scatter(eligible.glm_r, eligible.reconstruction_r, s=35, c='#237e9a',
               alpha=.8, edgecolors='white', linewidths=.45, zorder=3)
    ax.set(xlim=(lower, upper), ylim=(lower, upper),
           xlabel='GLM R',
           ylabel='Reconstruction model R')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.text(.04, .96, f'Reconstruction higher: {wins}/{len(eligible)} ({wins / len(eligible):.1%})',
            transform=ax.transAxes, va='top', fontsize=11)
    fig.suptitle('December 10 · Trial-to-trial modulation', fontsize=18, y=.96)
    fig.text(.5, .91, f'Each point = one neuron · {len(eligible)} neurons',
             ha='center', fontsize=11)
    destination = Path(output) / 'trial_modulation_correlation_scatter.png'
    fig.savefig(destination, dpi=180, facecolor='white')
    plt.close(fig)
    return destination


def run(cfg, workers):
    import torch
    from src.experiments.reconstruction.glm_benchmark import prepare
    from src.experiments.reconstruction.glm_neuron_trial_errors import frozen_predictions
    from src.experiments.reconstruction.glm_modulation_gallery_html import write_gallery

    if workers < 1:
        raise ValueError('Workers must be positive')
    torch.set_num_threads(cfg.cpu_threads)
    output = Path(cfg.output) / 'neuron_trial_comparison/trial_modulation_gallery'
    (output / 'plots').mkdir(parents=True, exist_ok=True)
    data = prepare(cfg)
    predictions = frozen_predictions(data, cfg)
    scores, condition_scores = score_neurons(data, predictions)
    scores.to_csv(output / 'neuron_modulation_scores.csv', index=False)
    condition_scores.to_csv(output / 'condition_modulation_scores.csv', index=False)
    plot_modulation_scatter(scores, output)
    print(f'{scores.rankable.sum()}/{len(scores)} neurons rankable. Rendering all neuron heatmaps.', flush=True)
    pairs = pd.read_csv(Path(cfg.output) / 'neuron_trial_comparison/neuron_trial_errors.csv')
    units = data['units']
    payloads = []
    for row in scores.to_dict('records'):
        n = int(np.flatnonzero(units.id.to_numpy() == row['unit_id'])[0])
        row['conditions'] = condition_scores[condition_scores.unit_id == row['unit_id']].set_index('condition').to_dict('index')
        payloads.append(dict(trials=data['trials'], units=units.iloc[[n]], counts=data['bin_counts'][:, n:n+1],
            baseline=data['baseline'][:, n:n+1], scale=data['scale'][n:n+1],
            predictions={model: predictions[model][:, n:n+1] for model in ('behavior', 'reconstruction')},
            pairs=pairs[pairs.unit_id == row['unit_id']], correlations=row,
            display_cfg=dict(output=str(output / 'plots'), dpi=135)))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(render_unit, payload) for payload in payloads]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 20 == 0 or completed == len(futures):
                print(f'Rendered {completed}/{len(futures)} neurons', flush=True)
    for image in scores.image:
        if not (output / image).is_file():
            raise FileNotFoundError(image)
    from omegaconf import OmegaConf
    source_cfg = OmegaConf.load(Path(cfg.source) / 'config.yaml')
    selection = source_cfg.get('unit_filter', {})
    criteria = []
    if selection.get('finite_drift_ptp', False):
        criteria.append('finite drift_ptp')
    if selection.get('default_qc', False):
        criteria.append('default_qc = True')
    note = f'{len(units)} neurons'
    if criteria:
        note += ' · ' + ' · '.join(criteria)
    note += f' · Reconstruction trained for {source_cfg.epochs} epochs · GLMs refitted on this population.'
    write_gallery(scores, output, note)
    ranked = scores[scores.rankable]
    print(f'Median Δr={ranked.delta_r.median():.3f}; reconstruction higher in {(ranked.delta_r > 0).mean():.1%}.', flush=True)
    print(scores.head(8)[['rank', 'unit_id', 'glm_r', 'reconstruction_r', 'delta_r', 'contributing_trials']].to_string(index=False), flush=True)
    print(f'Gallery: {output / "index.html"}', flush=True)
