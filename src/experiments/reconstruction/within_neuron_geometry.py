"""Within-neuron distance geometry: decoded curves, observed curves, and hidden bins."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
import torch
from omegaconf import OmegaConf

from src.common.checkpoints import load_checkpoint
from src.experiments.reconstruction.latent_maps import assemble_latents, decoder_features
from src.experiments.reconstruction.pooled_data import load_cached, response_masks


CONDITIONS = ['left_reward', 'right_reward', 'left_omission', 'right_omission']
SOURCES = ['reconstructed', 'observed_full', 'observed_hidden', 'reconstructed_matched_hidden']
LABELS = {'reconstructed': 'Reconstructed · all 35 bins', 'observed_full': 'Observed · all 35 bins',
          'observed_hidden': 'Observed · shared hidden bins',
          'reconstructed_matched_hidden': 'Reconstructed · matched hidden bins'}


def response_distances(curves, a, b, mask=None, minimum_bins=1):
    """RMSE and 1−Pearson r, with both curves evaluated on identical time bins."""
    left, right = curves[a].astype(float), curves[b].astype(float)
    valid = np.ones_like(left, dtype=bool) if mask is None else mask[a] & mask[b]
    count = valid.sum(1)
    divisor = np.maximum(count, 1)
    rmse = np.sqrt(np.where(valid, (left-right)**2, 0).sum(1) / divisor)
    lmean = np.where(valid, left, 0).sum(1) / divisor
    rmean = np.where(valid, right, 0).sum(1) / divisor
    lc = np.where(valid, left-lmean[:, None], 0)
    rc = np.where(valid, right-rmean[:, None], 0)
    denominator = np.sqrt((lc*lc).sum(1) * (rc*rc).sum(1))
    correlation = np.divide((lc*rc).sum(1), denominator, out=np.full(len(a), np.nan), where=denominator>1e-12)
    shape = 1-np.clip(correlation, -1, 1)
    rmse[count < minimum_bins] = np.nan
    shape[count < minimum_bins] = np.nan
    return {'curve_rmse': rmse, 'shape_distance': shape}, count


def rank_correlation(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def evaluate(distance, response, time_gap, selected, strata, a, b, cfg):
    valid = selected & np.isfinite(response)
    # Rank separately in each condition for the pooled within-condition statistic.
    # This prevents different condition-specific distance scales creating an association.
    x, y, time, pair_indices = [], [], [], []
    for category in np.unique(strata[valid]):
        idx = np.flatnonzero(valid & (strata == category))
        if len(idx) < cfg.minimum_pairs or len(np.unique(np.r_[a[idx], b[idx]])) < cfg.minimum_trials:
            continue
        x.extend((rankdata(distance[idx])-.5) / len(idx))
        y.extend((rankdata(response[idx])-.5) / len(idx))
        time.extend((rankdata(time_gap[idx])-.5) / len(idx))
        pair_indices.extend(idx)
    if not pair_indices:
        return None
    x, y, time = np.array(x), np.array(y), np.array(time)
    pair_indices = np.array(pair_indices)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rho = rank_correlation(x, y)
    design = np.column_stack([np.ones(len(time)), time])
    rx = x-design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y-design @ np.linalg.lstsq(design, y, rcond=None)[0]
    partial = rank_correlation(rx, ry)
    quantile = np.minimum((x*cfg.distance_quantiles).astype(int), cfg.distance_quantiles-1)
    trend = [float(y[quantile == q].mean()) if (quantile == q).any() else np.nan
             for q in range(cfg.distance_quantiles)]
    return dict(rho=rho, time_adjusted_rho=partial, pairs=len(pair_indices),
                trials=len(np.unique(np.r_[a[pair_indices], b[pair_indices]])),
                closest_response_percentile=trend[0], farthest_response_percentile=trend[-1], trend=trend)


def run(cfg):
    torch.set_num_threads(cfg.cpu_threads)
    source, output = Path(cfg.source), Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    checkpoint = load_checkpoint(source / 'checkpoint_best.pt')
    original = OmegaConf.create(checkpoint['config'])
    record = load_cached(original, source)[checkpoint['recording']]
    trials, units = record['trials'], record['units']
    identity, states = assemble_latents(source, checkpoint, trials, units)
    joint, decoded = decoder_features(checkpoint, identity, states, cfg)
    full_hidden = response_masks(record['targets'].shape, original.masking.fraction,
                                original.masking.block_bins, original.seed+10000).numpy()
    held = np.flatnonzero(trials.split.eq('validation'))
    trials = trials.iloc[held].reset_index(drop=True)
    joint, decoded = joint[held], decoded[held]
    observed = record['targets'].numpy()[held]
    hidden = full_hidden[held]
    spikes = record['counts'].numpy()[held].sum(-1)
    a, b = np.triu_indices(len(held), k=1)
    conditions = trials.condition.to_numpy()
    same_condition = conditions[a] == conditions[b]
    time_gap = np.abs(trials.onset_s.to_numpy()[a]-trials.onset_s.to_numpy()[b])
    strata = np.array([CONDITIONS.index(c) for c in conditions[a]])
    rows, trend_rows, examples = [], [], {}
    for n, unit in enumerate(units.itertuples()):
        distance = pdist(joint[:, n].astype(float))
        active = (spikes[a, n]>cfg.active_spike_threshold) & (spikes[b, n]>cfg.active_spike_threshold)
        response = {}
        for name, curves, mask in [('reconstructed', decoded[:, n], None),
                                    ('observed_full', observed[:, n], None),
                                    ('observed_hidden', observed[:, n], hidden[:, n]),
                                    ('reconstructed_matched_hidden', decoded[:, n], hidden[:, n])]:
            response[name], _ = response_distances(curves, a, b, mask,
                cfg.minimum_shared_hidden_bins if mask is not None else 1)
        # Compare decoded and observed geometry on the exact same trial pairs and bins.
        for metric in response['observed_hidden']:
            common = np.isfinite(response['observed_hidden'][metric]) & np.isfinite(response['reconstructed_matched_hidden'][metric])
            response['observed_hidden'][metric][~common] = np.nan
            response['reconstructed_matched_hidden'][metric][~common] = np.nan
        for subset, permitted in [('all_pairs', np.ones(len(a), bool)), ('active_pairs', active)]:
            for group in ['all_conditions', 'within_condition', *CONDITIONS]:
                selected = permitted.copy()
                group_strata = np.zeros(len(a), int)
                if group != 'all_conditions':
                    selected &= same_condition
                    group_strata = strata
                if group in CONDITIONS:
                    selected &= conditions[a] == group
                for name in SOURCES:
                    for metric, differences in response[name].items():
                        result = evaluate(distance, differences, time_gap, selected, group_strata, a, b, cfg)
                        if result is None:
                            continue
                        trend = result.pop('trend')
                        common = dict(unit_id=unit.id, region=unit.ccf_acronym, cell_type=unit.label,
                                      subset=subset, group=group, response=name, metric=metric)
                        rows.append(dict(common, **result))
                        if group in ('all_conditions', 'within_condition'):
                            trend_rows.extend(dict(common, quantile=q+1, response_percentile=v)
                                              for q,v in enumerate(trend))
        if unit.id in cfg.example_units:
            examples[int(unit.id)] = dict(distance=distance, responses=response, decoded=decoded[:, n],
                                          observed=observed[:, n])
        if (n+1)%50 == 0 or n+1 == len(units):
            print(f'Analyzed {n+1}/{len(units)} neurons', flush=True)
    scores = pd.DataFrame(rows)
    trends = pd.DataFrame(trend_rows)
    keys = ['unit_id', 'subset', 'group', 'metric']
    supported = pd.MultiIndex.from_frame(scores.loc[scores.response.eq('observed_hidden'), keys])
    # Constant observed distances cannot yield a correlation; exclude their decoded
    # counterparts as well from the explicitly matched comparison.
    for frame in (scores, trends):
        unsupported = frame.response.eq('reconstructed_matched_hidden') & ~pd.MultiIndex.from_frame(frame[keys]).isin(supported)
        frame.drop(index=frame.index[unsupported], inplace=True)
    scores.to_csv(output / 'neuron_geometry_scores.csv', index=False)
    trends.to_csv(output / 'distance_quantile_trends.csv', index=False)
    summary = scores.groupby(['subset', 'group', 'response', 'metric']).agg(
        neurons=('unit_id', 'nunique'), median_rho=('rho', 'median'),
        positive_fraction=('rho', lambda v: (v>0).mean()), median_time_adjusted_rho=('time_adjusted_rho', 'median'),
        closest_percentile=('closest_response_percentile', 'median'),
        farthest_percentile=('farthest_response_percentile', 'median')).reset_index()
    summary.to_csv(output / 'summary.csv', index=False)
    plot_summary(scores, trends, output)
    plot_examples(examples, trials, output)
    write_report(summary, output, cfg, len(held))
    print(summary[summary.group.isin(['all_conditions','within_condition'])].to_string(index=False), flush=True)
    print(output.resolve(), flush=True)


def plot_summary(scores, trends, output):
    colors = {'reconstructed': '#237e9a', 'observed_full': '#969696', 'observed_hidden': '#ad5f9c'}
    for metric, metric_title in [('curve_rmse', 'Response differences · amplitude and shape'),
                                  ('shape_distance', 'Response shape differences · mean and amplitude removed')]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True, sharex=True, sharey=True)
        for r, group in enumerate(['all_conditions', 'within_condition']):
            for c, name in enumerate(SOURCES[:3]):
                ax = axes[r,c]
                selected = scores[(scores.subset=='all_pairs') & (scores.group==group)
                                  & (scores.response==name) & (scores.metric==metric)]
                ax.hist(selected.rho, bins=np.linspace(-1,1,31), color=colors[name], alpha=.8)
                ax.axvline(0, color='.45', ls='--', lw=1)
                if len(selected):
                    ax.axvline(selected.rho.median(), color='black', lw=1.5)
                ax.set_title(LABELS[name], fontsize=11)
                ax.text(.03,.96,f'n = {len(selected)} neurons\nMedian ρ = {selected.rho.median():.3f}',
                        transform=ax.transAxes, va='top', fontsize=10)
                ax.spines[['top','right']].set_visible(False)
                if c==0:
                    ax.set_ylabel(('Across all trial types' if r==0 else 'Within choice/outcome')+'\nNeurons')
                if r==1:
                    ax.set_xlabel('Latent-distance / response-distance correlation (ρ)')
        fig.suptitle('Within-neuron joint geometry · Held-out trials\n'+metric_title,fontsize=16)
        fig.savefig(output / f'{metric}_correlations.png',dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True,sharey=True)
    for ax, metric, title in zip(axes,['curve_rmse','shape_distance'],['Amplitude and shape','Shape only']):
        for name in SOURCES[:3]:
            selected=trends[(trends.subset=='all_pairs') & (trends.group=='within_condition')
                            & (trends.metric==metric) & (trends.response==name)]
            curve=selected.groupby('quantile').response_percentile.agg(['median',lambda v:v.quantile(.25),lambda v:v.quantile(.75)])
            ax.plot(curve.index,curve['median']*100,'o-',label=LABELS[name],color=colors[name])
            ax.fill_between(curve.index,curve.iloc[:,1]*100,curve.iloc[:,2]*100,color=colors[name],alpha=.12)
        ax.axhline(50,ls='--',color='.5',lw=1)
        ax.set(title=title,xticks=range(1,6),xlabel='Latent-distance fifth (1 = closest; 5 = farthest)',ylim=(0,100))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Response-difference percentile\nLower = more similar responses')
    axes[1].legend(frameon=False,fontsize=9)
    fig.suptitle('Same neuron, same choice/outcome · Held-out trials\nMedian across neurons; shading = middle 50% of neurons',fontsize=14)
    fig.savefig(output/'distance_response_trends.png',dpi=180)
    plt.close(fig)


def plot_examples(examples, trials, output):
    for unit, example in examples.items():
        matrices=[squareform(example['distance']), squareform(example['responses']['reconstructed']['curve_rmse']),
                  squareform(example['responses']['observed_full']['curve_rmse'])]
        fig,axes=plt.subplots(1,3,figsize=(13,4.8),constrained_layout=True,sharex=True,sharey=True)
        for ax,matrix,title in zip(axes,matrices,['Joint-representation distance','Reconstructed-curve RMSE','Observed-curve RMSE']):
            np.fill_diagonal(matrix,np.nan)
            artist=ax.imshow(matrix,origin='upper',cmap='viridis',vmin=0,vmax=np.nanpercentile(matrix,98),
                              extent=(.5,len(trials)+.5,len(trials)+.5,.5))
            fig.colorbar(artist,ax=ax,location='bottom',fraction=.045,pad=.10)
            ax.set(title=title,xlabel='Held-out trial (chronological)')
        axes[0].set_ylabel('Held-out trial (chronological)')
        fig.suptitle(f'Unit {unit} · Pairwise differences across held-out trials\nEach panel has its own scale; color limits at the 98th percentile',fontsize=14)
        fig.savefig(output/f'unit_{unit}_distance_matrices.png',dpi=180)
        plt.close(fig)


def write_report(summary, output, cfg, held_count):
    images=['distance_response_trends.png','curve_rmse_correlations.png','shape_distance_correlations.png']
    images += [f'unit_{unit}_distance_matrices.png' for unit in cfg.example_units]
    html='''<!doctype html><meta charset="utf-8"><title>Within-neuron response geometry</title>
<style>body{font:16px system-ui;max-width:1600px;margin:25px auto;padding:0 20px;line-height:1.5}img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{padding:5px;border:1px solid #ddd}</style>
<h1>Within-neuron response geometry · Non-repulsion model</h1>'''
    html+=f'<p>All pairings among {held_count} original validation trials, separately for each neuron. No trial smoothing. '
    html+='Latent distance is Euclidean in the full 256D joint representation. Response RMSE uses the model’s baseline-relative, neuron-scaled 100-ms response curves. '
    html+='Shape distance is 1 − temporal Pearson correlation, removing each curve’s constant offset and positive amplitude scaling. Flat curves have undefined shape and are excluded.</p>'
    html+=f'<p>Hidden-bin comparisons require ≥{cfg.minimum_shared_hidden_bins} bins hidden in BOTH trials. Each statistic requires ≥{cfg.minimum_pairs} pairs spanning ≥{cfg.minimum_trials} trials. '
    html+='Within-condition results rank distances separately within each choice/outcome condition and then pool those ranks. Positive ρ means latent separation accompanies response differences.</p>'
    html+='<p>The main figures use all eligible pairs. CSV tables also show an active-pair sensitivity analysis (>5 spikes in both full trial windows) and partial rank correlations adjusting for recording-time separation. '
    html+='Pairwise observations share trials; no independent-pair p-values are reported. Validation trials previously informed checkpoint selection. '
    html+='Reconstructed curves are the decoder’s linear output from these joint vectors, so their association is an internal geometry check; unseen observed spikes provide the more independent check. '
    html+='Observed full-bin curves include visible inputs and are descriptive. Hidden-bin curves can still be noisy and are scored on different bin subsets for different pairs.</p>'
    html+=''.join(f'<a href="{image}"><img src="{image}"></a>' for image in images)
    html+='<h2>Numerical summary</h2>'+summary.to_html(index=False,float_format=lambda x:f'{x:.3f}')
    html+='<p><a href="neuron_geometry_scores.csv">Per-neuron scores</a> · <a href="summary.csv">Summary CSV</a></p>'
    (output/'index.html').write_text(html)
