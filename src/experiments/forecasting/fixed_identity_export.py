"""Export dynamic states, time-held-out forecast checks, and per-neuron state profiles."""
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from src.models.population_forecast import poisson_nll
from src.experiments.forecasting.fixed_identity_data import window_starts, make_batch


@torch.inference_mode()
def export_results(cfg, records, model, output):
    cache = output / 'cache'
    cache.mkdir(exist_ok=True)
    stride = int(round(cfg.evaluation.stride_s / cfg.bin_size_s))
    if stride < cfg.model.time_bins + cfg.model.forecast_bins:
        raise ValueError('Evaluation windows must have disjoint context and future intervals')
    tables, all_states, forecast_rows = [], [], []
    for key, record in records.items():
        print(f'Exporting dynamic states and forecasts: {key}', flush=True)
        identity = torch.as_tensor(record['identities'], device=cfg.device)
        rows, states, rates = [], [], []
        for partition in ['train', 'probe', 'test']:
            starts = window_starts(record, cfg, partition, stride=stride)
            part_states = []
            for i in range(0, len(starts), cfg.batch_size):
                batch_starts = starts[i:i + cfg.batch_size]
                counts, ids, mask, targets = make_batch(record, batch_starts, cfg)
                state = model(counts, mask).population_state
                part_states.append(state.cpu().numpy())
                rates.extend((counts.mean((1, 2)) / cfg.bin_size_s).cpu().numpy())
            values = np.concatenate(part_states)
            states.append(values)
            rows.extend(dict(recording_id=key, animal=record['units'].animal.iloc[0],
                             session=record['units'].session.iloc[0], partition=partition,
                             start_bin=int(start), context_start_source_s=record['start_source_s'] + start * cfg.bin_size_s,
                             forecast_start_source_s=record['start_source_s'] + (start + cfg.model.time_bins) * cfg.bin_size_s)
                        for start in starts)
            if partition == 'train':
                continue
            shifted = np.roll(values, len(values) // 2, axis=0)
            total = dict(forecast=0., shifted_dynamic=0., train_unit_mean=0., shrunk_context_mean=0.)
            for i in range(0, len(starts), cfg.batch_size):
                counts, ids, mask, target = make_batch(record, starts[i:i + cfg.batch_size], cfg)
                state = torch.as_tensor(values[i:i + cfg.batch_size], device=cfg.device)
                wrong = torch.as_tensor(shifted[i:i + cfg.batch_size], device=cfg.device)
                mean = torch.as_tensor(record['train_mean'], device=cfg.device)[None, :, None].clamp_min(1e-6)
                mean = mean.expand_as(target)
                prior = cfg.evaluation.forecast_prior_s / cfg.bin_size_s
                shrunk = (counts.sum(-1, keepdim=True) + prior * mean) / (cfg.model.time_bins + prior)
                predictions = dict(forecast=model.forecaster(ids, state[:, None].expand(-1, len(identity), -1)),
                                   shifted_dynamic=model.forecaster(ids, wrong[:, None].expand(-1, len(identity), -1)),
                                   train_unit_mean=mean, shrunk_context_mean=shrunk.clamp_min(1e-6))
                for name, prediction in predictions.items():
                    total[name] += len(counts) * poisson_nll(prediction, target).mean().item()
            for name, value in total.items():
                forecast_rows.append(dict(recording_id=key, partition=partition, representation=name,
                                          windows=len(starts), nll=value / len(starts)))
        table = pd.DataFrame(rows)
        table['population_rate_hz'] = rates
        tables.append(table)
        all_states.append(np.concatenate(states))
    windows = pd.concat(tables, ignore_index=True)
    states = np.concatenate(all_states)
    if not np.isfinite(states).all():
        raise ValueError('Nonfinite dynamic state export')
    training = windows.partition.eq('train').to_numpy()
    with threadpool_limits(limits=cfg.cpu_threads):
        clustering = KMeans(n_clusters=cfg.evaluation.state_groups, n_init=10, random_state=cfg.seed).fit(states[training])
        windows['state_group'] = clustering.predict(states)
        projection = PCA(n_components=2).fit(states[training])
        windows[['pc_1', 'pc_2']] = projection.transform(states)
    np.savez_compressed(cache / 'dynamic_states.npz', states=states, centers=clustering.cluster_centers_,
                        pca_components=projection.components_, pca_mean=projection.mean_)
    windows.to_csv(output / 'dynamic_windows.csv', index=False)
    forecasts = pd.DataFrame(forecast_rows)
    forecasts.to_csv(output / 'forecast_scores_by_recording.csv', index=False)
    summary = forecasts.groupby(['partition', 'representation']).nll.agg(['mean', 'min', 'max']).reset_index()
    summary.to_csv(output / 'forecast_summary.csv', index=False)
    centers = torch.as_tensor(clustering.cluster_centers_, device=cfg.device)
    profiles = []
    for key, record in records.items():
        local = windows[windows.recording_id.eq(key)]
        identity = torch.as_tensor(record['identities'], device=cfg.device)
        for group in range(cfg.evaluation.state_groups):
            selected = local[local.state_group.eq(group)]
            predicted = model.forecaster(identity, centers[group].expand(len(identity), -1)).mean(-1).cpu().numpy() / cfg.bin_size_s
            observed = np.zeros(len(identity), dtype=float)
            for start in selected.start_bin:
                end = int(start) + cfg.model.time_bins
                observed += record['counts'][:, end:end + cfg.model.forecast_bins].sum(1)
            observed = (observed / (len(selected) * cfg.model.forecast_bins * cfg.bin_size_s)
                        if len(selected) else np.full(len(identity), np.nan))
            part = record['units'][['global_unit_id', 'recording_id', 'region', 'label', 'decoder_label']].copy()
            part['state_group'] = group
            part['observed_windows'] = len(selected)
            part['observed_future_rate_hz'] = observed
            part['decoded_center_rate_hz'] = predicted
            profiles.append(part)
    pd.concat(profiles, ignore_index=True).to_csv(output / 'neuron_state_profiles.csv', index=False)
    plot_summary(cfg, output, windows, forecasts, projection.explained_variance_ratio_)
    page = ['<!doctype html><meta charset="utf-8"><title>Fixed-identity dynamic states</title>',
            '<body style="font:16px/1.6 system-ui;max-width:1500px;margin:30px auto;padding:20px">',
            '<h1>Forecast-organized dynamic states with fixed NuCLR identities</h1>',
            f'<p>{len(records)} recordings; {sum(len(r["units"]) for r in records.values()):,} frozen neuron identities; '
            f'{len(windows):,} exported windows. Existing population forecast model and state-swap geometry. '
            'Identity contrastive learning is disabled; no trial or region labels train the model.</p>',
            '<p>Dynamic fitting excludes probe/test time blocks. Static identities and their source encoder used all recordings and times; '
            'these diagnostics test the dynamic stage with transductively pretrained identities. '
            'Geometry ranks state substitutions within recordings, as in the original implementation. Cross-recording state alignment is not guaranteed.</p>',
            '<p>State groups are fitted to training states only. Neuron profiles include observed future firing and decoder predictions '
            'at each state center. Zero observed windows means the decoded center is unsupported in that recording. '
            'Observed profiles summarize all exported partitions and are descriptive, not held-out performance metrics.</p>',
            '<img style="max-width:100%" src="dynamic_state_pca.png">',
            '<img style="max-width:100%" src="forecast_validation.png">',
            '<p><a href="dynamic_windows.csv">Dynamic window coordinates and groups</a> · '
            '<a href="neuron_state_profiles.csv">Per-neuron response profiles</a> · '
            '<a href="forecast_scores_by_recording.csv">Forecast validation by recording</a> · '
            '<a href="training.csv">Training history</a> · <a href="recordings.csv">Recording inventory</a></p></body>']
    (output / 'index.html').write_text('\n'.join(page))
    print(summary.to_string(index=False), flush=True)
    print(f'Dynamic states and neuron profiles saved: {output / "index.html"}', flush=True)


def plot_summary(cfg, output, windows, forecasts, variance):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import FuncNorm
    from matplotlib.lines import Line2D
    points = windows.iloc[np.random.default_rng(cfg.seed).permutation(len(windows))]
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), layout='constrained')
    colors = list(plt.get_cmap('tab20').colors) + list(plt.get_cmap('tab20b').colors)
    palette = dict(zip(windows.recording_id.unique(), colors))
    axes[0].scatter(points.pc_1, points.pc_2, c=points.recording_id.map(palette), s=3, alpha=.5, linewidths=0)
    handles = [Line2D([], [], color=color, marker='o', linestyle='', markersize=4, label=key.replace('_experiment', ' · exp'))
               for key, color in palette.items()]
    axes[0].legend(handles=handles, loc='center left', bbox_to_anchor=(1, .5), fontsize=6, frameon=False)
    scatter = axes[1].scatter(points.pc_1, points.pc_2, c=points.population_rate_hz, s=3, alpha=.5, linewidths=0,
                              cmap='viridis', norm=FuncNorm((np.log1p, np.expm1), vmin=0, vmax=points.population_rate_hz.max()))
    fig.colorbar(scatter, ax=axes[1], label='Mean population firing rate (Hz)', shrink=.6)
    for ax, title in zip(axes, ['Recording', 'Population firing rate']):
        ax.set(title=title, xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})')
    fig.suptitle('Dynamic population states · PCA fitted on training windows', fontsize=18)
    fig.savefig(output / 'dynamic_state_pca.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    history = pd.read_csv(output / 'training.csv')
    axes[0].plot(history.epoch, history.forecast_nll, 'o-')
    axes[0].set(xlabel='Epoch', ylabel='Training Poisson NLL', title='Forecast learning')
    scores = forecasts[forecasts.partition.eq('test')].pivot(index='recording_id', columns='representation', values='nll')
    order = ['forecast', 'shifted_dynamic', 'train_unit_mean', 'shrunk_context_mean']
    for _, row in scores.iterrows():
        axes[1].plot(range(len(order)), row[order], '.-', color='#aaa', alpha=.6)
    axes[1].plot(range(len(order)), scores[order].mean(), 'o-', color='#2575b5', label='Equal-recording mean')
    axes[1].set(xticks=range(len(order)), xticklabels=[x.replace('_', '\n') for x in order],
                ylabel='Test Poisson NLL (lower is better)', title='Dynamic-stage held-out time')
    axes[1].legend()
    fig.savefig(output / 'forecast_validation.png', dpi=170)
    plt.close(fig)
