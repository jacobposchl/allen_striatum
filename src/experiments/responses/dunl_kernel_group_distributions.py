"""Descriptive kernel-use distributions with paired-neuron outcome summaries."""
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute, resolve
from src.data.recording import Recording
from src.data.task import read_trials
from src.data.unit_filters import load_unit_filters, unit_filter_mask
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.dunl_interleaved_search import fingerprint
from src.experiments.responses.dunl_search_fit import prepare_data
from src.experiments.responses.dunl_kernel_occupancy import kernel_contributions
from src.experiments.responses.dunl_shape_biology import behavioral_labels
from src.experiments.responses.dunl_kernel_occupancy_plot import CELL_COLORS, REGION_COLORS
from src.models.dunl_response import load_reference, make_model, predict


OUTCOME_COLORS = {'Reward': '#368c72', 'Omission': '#885fa5'}


def draw(groups, title, xlabel, path, bins):
    """Each group is (label, N-by-K values, observation weights, color)."""
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(4, 2, figsize=(10, 9), layout='constrained')
    for k, ax in enumerate(axes.flat):
        maximum = max(values[:, k].max()*100 for _, values, _, _ in groups)
        maximum = max(5, np.ceil(maximum/5)*5)
        edges = np.linspace(0, maximum, bins+1)
        for label, values, weights, color in groups:
            ax.hist(values[:, k]*100, bins=edges, weights=weights, density=True,
                histtype='stepfilled', color=color, alpha=.17)
            ax.hist(values[:, k]*100, bins=edges, weights=weights, density=True,
                histtype='step', color=color, linewidth=1.5, label=label)
            ax.axvline(np.average(values[:, k]*100, weights=weights), color=color, lw=1, ls='--')
        ax.set(title=f'Kernel {k+1}', xlim=(0, maximum), ylabel='Density')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.grid(axis='y', alpha=.12)
        if k >= 6:
            ax.set_xlabel(xlabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncol=2,
               title=title, fontsize=10)
    fig.savefig(path, dpi=190, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    source, output, cache = map(resolve, [cfg.source, cfg.output, cfg.cache])
    saved = OmegaConf.load(source/'config.yaml')
    cfg.unit_filters = load_unit_filters()
    if OmegaConf.to_container(saved.unit_filters) != OmegaConf.to_container(cfg.unit_filters):
        raise ValueError('Fitted model differs from shared unit filters')
    original = OmegaConf.load(resolve(saved.visualization.source)/'config.yaml')
    original_cfg = OmegaConf.create({k: v for k, v in OmegaConf.to_container(original).items() if k != 'resolved'})
    if fingerprint(original_cfg, original.resolved.source_config) != saved.resolved.fingerprint:
        raise ValueError('Model source data or code changed since fitting')
    source_cfg = saved.resolved.source_config
    model_hash = hashlib.sha256((source/'model.pt').read_bytes()).hexdigest()
    units = pd.read_csv(source/'units.csv')
    if not unit_filter_mask(units, cfg.unit_filters).all():
        raise ValueError('Saved cohort fails shared filters')
    if cache.exists():
        with np.load(cache) as cached:
            if str(cached['model_sha256']) != model_hash:
                raise ValueError('Trial kernel usage cache does not match final model')
            amplitude = cached['contribution_rms']
            unit_ids, trial_ids = cached['unit_index'], cached['source_trial_row']
    else:
        sessions, current, _, _ = collect_trials(source_cfg)
        np.testing.assert_array_equal(current.global_unit_id, units.global_unit_id)
        splits = pd.read_csv(source/'trial_splits.csv')
        for session in sessions:
            recording = session['units'].recording_file.iloc[0]
            local = splits[splits.recording_file == recording].set_index('source_trial_row')
            local = local.loc[session['trials'].source_trial_row]
            np.testing.assert_allclose(local.go_cue_s, session['trials'].goCue_start_time)
            session['split'] = local.split.to_numpy()
        fitted = torch.load(source/'model.pt', map_location='cpu', weights_only=False)
        np.testing.assert_array_equal(fitted['unit_ids'], units.global_unit_id)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        spec = fitted['spec']
        model_cfg = OmegaConf.merge(saved, {'unrolling_steps': spec['steps']})
        reference = load_reference(resolve(saved.reference_root)/'model.py', saved.reference_sha256)
        model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], model_cfg, device)
        model.load_state_dict(fitted['state_dict'])
        model.eval()
        data = prepare_data(sessions, ['test'], fitted['background'], device)
        amplitude = np.empty((len(data['unit']), spec['kernels']), np.float32)
        print(f'Inferring trial-level kernel contributions for {len(amplitude):,} neuron-trials.', flush=True)
        with torch.no_grad():
            for start in range(0, len(amplitude), cfg.batch_size):
                stop = min(start+cfg.batch_size, len(amplitude))
                y = data['counts'][start:stop]
                _, code = predict(model, y, torch.ones_like(y), data['background'][data['unit'][start:stop]])
                amplitude[start:stop] = kernel_contributions(model, code).square().mean(dim=-1).sqrt().cpu().numpy()
        unit_ids, trial_ids = data['unit'], data['trial']
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, contribution_rms=amplitude, unit_index=unit_ids,
            source_trial_row=trial_ids, model_sha256=model_hash)
    if not np.isfinite(amplitude).all() or np.any(amplitude < 0):
        raise ValueError('Invalid per-trial contribution strengths')
    fields = ['unit_index', 'animal', 'recording_file', 'label', 'ccf_acronym']
    meta = pd.DataFrame(dict(unit_index=unit_ids, source_trial_row=trial_ids)).merge(
        units[fields], on='unit_index', validate='many_to_one')
    annotations = []
    for recording in units.recording_file.unique():
        with Recording(resolve(source_cfg.recording_root)/(recording+'.h5')) as rec:
            trials = behavioral_labels(read_trials(rec, 0.))
        annotations.append(trials[['source_trial_row', 'condition', 'goCue_start_time']].assign(recording_file=recording))
    meta = meta.merge(pd.concat(annotations), on=['recording_file', 'source_trial_row'], validate='many_to_one', how='left')
    if len(meta) != len(amplitude) or meta.condition.isna().any():
        raise ValueError('Missing or duplicated behavioral annotations')
    splits = pd.read_csv(source/'trial_splits.csv')
    check = meta.merge(splits, on=['recording_file', 'source_trial_row'], validate='many_to_one')
    assert len(check) == len(meta) and check.split.eq('test').all()
    np.testing.assert_allclose(check.goCue_start_time, check.go_cue_s)
    columns = [f'kernel_{k+1}' for k in range(amplitude.shape[1])]
    values = pd.DataFrame(amplitude, columns=columns)
    means = values.groupby(meta.unit_index).mean()
    shares = means.div(means.sum(axis=1), axis=0)
    previous = pd.read_csv(source/'unit_kernel_usage.csv').pivot(index='unit_index', columns='kernel', values='usage_share')
    np.testing.assert_allclose(shares.to_numpy(), previous.to_numpy(), rtol=2e-5, atol=1e-7)
    output.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for field, groups, colors, name, title in [
        ('ccf_acronym', ['CP', 'ACB'], REGION_COLORS, 'anatomy', 'CP versus ACB neurons'),
        ('label', ['D1', 'D2'], CELL_COLORS, 'cell_type', 'D1 versus D2 neurons')]:
        plotted = []
        for group in groups:
            rows = units[units[field] == group].unit_index
            x = shares.loc[rows].to_numpy()
            plotted.append((f'{group} · {len(x)} neurons', x, None, colors[group]))
            for k in range(len(columns)):
                summary_rows.append(dict(comparison=name, group=group, kernel=k+1, neurons=len(x),
                    mean_usage_pct=100*x[:, k].mean(), median_usage_pct=100*np.median(x[:, k])))
        draw(plotted, title, 'Within-neuron kernel usage (%)', output/(name+'_distributions.png'), cfg.histogram_bins)
    outcome_mean = values.groupby([meta.unit_index, meta.condition]).mean()
    outcome_shares = outcome_mean.div(outcome_mean.sum(axis=1), axis=0)
    counts = meta.groupby(['unit_index', 'condition']).size().unstack(fill_value=0)
    paired = counts.index[(counts.Reward > 0) & (counts.Omission > 0)]
    plotted, trial_groups = [], []
    total = amplitude.sum(axis=1)
    trial_shares = np.divide(amplitude, total[:, None], out=np.zeros_like(amplitude), where=total[:, None] > 0)
    for condition, color in OUTCOME_COLORS.items():
        x = outcome_shares.xs(condition, level='condition').loc[paired].to_numpy()
        plotted.append((f'{condition} · {len(paired)} paired neurons', x, None, color))
        take = meta.condition.eq(condition) & meta.unit_index.isin(paired) & (total > 0)
        trial_table = meta.loc[take]
        weights = 1/trial_table.groupby('unit_index').unit_index.transform('size').to_numpy()
        if trial_table.unit_index.nunique() != len(paired):
            raise ValueError('An outcome has no defined trial usage for a paired neuron')
        np.testing.assert_allclose(trial_shares[take].sum(axis=1), 1., atol=1e-6)
        trial_groups.append((f'{condition} · {len(trial_table):,} neuron-trials', trial_shares[take], weights, color))
        for k in range(len(columns)):
            summary_rows.append(dict(comparison='outcome_paired_neurons', group=condition, kernel=k+1,
                neurons=len(paired), mean_usage_pct=100*x[:, k].mean(), median_usage_pct=100*np.median(x[:, k])))
    draw(plotted, 'Reward versus omission · same neurons', 'Within-neuron outcome-specific usage (%)',
         output/'outcome_neuron_distributions.png', cfg.histogram_bins)
    draw(trial_groups, 'Reward versus omission trials · equal neuron weighting', 'Within-trial kernel usage (%)',
         output/'outcome_trial_distributions.png', cfg.histogram_bins)
    outcome_shares.join(meta.groupby(['unit_index', 'condition']).size().rename('trials')).reset_index().to_csv(
        output/'neuron_outcome_usage.csv', index=False)
    pd.DataFrame(summary_rows).to_csv(output/'distribution_summary.csv', index=False)
    meta.to_csv(output/'test_trial_annotations.csv', index=False)
    unique = meta.drop_duplicates(['recording_file', 'source_trial_row'])
    cfg.resolved = dict(model_sha256=model_hash, model=OmegaConf.to_container(saved.resolved.selected),
        units=len(units), test_neuron_trials=len(meta), paired_outcome_neurons=len(paired),
        unique_trials_by_outcome={str(k): int(v) for k, v in unique.condition.value_counts().items()},
        neuron_trials_by_outcome={str(k): int(v) for k, v in meta.condition.value_counts().items()},
        undefined_trial_shares=int((total == 0).sum()),
        undefined_trial_shares_by_outcome={str(k): int(v) for k, v in meta.loc[total == 0].condition.value_counts().items()},
        usage='RMS additive log-rate component over -0.5 to 5 s; average strengths over trials then normalize across kernels per neuron',
        trial_usage='Normalize each neuron-trial RMS vector; weight each neuron equally within each outcome density',
        outcome='Left/right response, known reward status, no automatic water, valid outcome within 5 s of cue; no response and excluded trials omitted from reward/omission comparison',
        distributions='Normalized densities, dashed lines are means; x-axis limits vary by kernel; no neuron eligibility overrides',
        interpretation='Descriptive distributions; anatomy and cell type use equal-neuron weighting, not animal matching; outcome curves use same neurons, not choice/time/expectation matching')
    OmegaConf.save(cfg, output/'config.yaml')
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)
    print('Unique test-trial outcomes:', unique.condition.value_counts().to_dict(), flush=True)
    print(f'Complete: {output}', flush=True)
