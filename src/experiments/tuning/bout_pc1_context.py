"""Saved left-reward PC1 trajectories with behavior and observed population rate."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import audit_trials


def select_correlated_neurons(scores, target_neurons, output):
    """Select an existing hierarchy branch by approximate size, not a pairwise-r cutoff."""
    from scipy.cluster.hierarchy import leaves_list, linkage, to_tree
    from scipy.spatial.distance import squareform

    corr = scores.corr(min_periods=3).to_numpy()
    assert np.isfinite(corr).all()
    distance = np.clip(1-corr, 0, 2)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance), method='average', optimal_ordering=True)
    order = pd.read_csv(output / 'left_reward_pc1_correlations/neuron_order.csv')
    np.testing.assert_array_equal(scores.columns.to_numpy()[leaves_list(tree)], order.unit_id)
    _, nodes = to_tree(tree, rd=True)
    candidates = [node for node in nodes if 1 < node.count < scores.shape[1]]
    branch = min(candidates, key=lambda node: (abs(node.count-target_neurons), node.dist, node.id))
    selected = scores.columns.to_numpy()[branch.pre_order()]
    membership = order.loc[order.unit_id.isin(selected)].copy()
    pairs = pd.read_csv(output / 'left_reward_pc1_correlations/pairwise_correlations.csv')
    pairs = pairs.loc[pairs.unit_id_a.isin(selected) & pairs.unit_id_b.isin(selected)]
    assert len(pairs) == len(selected)*(len(selected)-1)//2
    summary = pd.DataFrame([dict(target_neurons=target_neurons, selected_neurons=len(selected),
        hierarchy_node=branch.id, first_rank=membership.hierarchical_rank.min(),
        last_rank=membership.hierarchical_rank.max(), n_pairs=len(pairs),
        sliding_median_r=pairs.sliding_r.median(), nonoverlapping_median_r=pairs.nonoverlapping_r.median(),
        sliding_positive_fraction=pairs.sliding_r.gt(0).mean(),
        sliding_fraction_r_ge_0_5=pairs.sliding_r.ge(.5).mean(),
        selection='Average-linkage branch nearest requested neuron count; selected on sliding PC1 scores')])
    print(summary.to_string(index=False))
    return membership, summary


def run(cfg, bin_size_ms, cluster_target_neurons=None):
    output = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    change_cfg = OmegaConf.load(resolve(cfg.change_config))
    pca_cfg = OmegaConf.load(resolve(cfg.pca_config))
    source = resolve(change_cfg.output)
    ids = pd.read_csv(output / 'row_order.csv').sort_values('row_rank').unit_id.to_numpy()
    saved = pd.read_csv(output / 'rolling_pc1_scores.csv').query('condition == "left_reward"')
    scores = saved.pivot(index='condition_trial', columns='unit_id', values='pc1_score').sort_index()
    assert set(scores.columns) == set(ids)
    scores = scores.loc[:, ids]
    if cluster_target_neurons is not None:
        group_membership, group_summary = select_correlated_neurons(scores, cluster_target_neurons, output)
        ids = group_membership.unit_id.to_numpy()
        scores = scores.loc[:, ids]
    trials = pd.read_csv(source / 'trials.csv')
    events = pd.read_csv(resolve(pca_cfg.duration_events))
    event_counts = events.groupby('trial_index').size().reindex(trials.trial_index)
    np.testing.assert_array_equal(event_counts, trials.bouts)
    with np.load(source / 'cache/response_change.npz') as cached:
        indices = pd.Index(cached['unit_ids']).get_indexer(ids)
        assert (indices >= 0).all()
        time = cached['response_times_s']
        # Match the observed response-rate definition used in the block annotations.
        use_time = (time >= 0) & (time < 3)
        assert use_time.sum() == round(3 / float(change_cfg.bin_size_s))
        rates = (cached['baseline_relative_response_hz'][:, indices][:, :, use_time].mean(axis=2)
                 + cached['baseline_hz'][:, indices])
    assert rates.shape == (len(trials), len(ids)) and np.isfinite(rates).all()
    assert rates.min() >= -1e-9

    with Recording(change_cfg.recording) as recording:
        audited, _ = audit_trials(recording)
        matched = audited.loc[trials.trial_index]
        assert matched.usable.all()
        left = trials.condition.str.startswith('left_').to_numpy()
        np.testing.assert_array_equal(matched.animal_response, np.where(left, 0, 1))
        np.testing.assert_array_equal(matched.rewarded.astype(bool), trials.condition.str.endswith('_reward'))
        trials['reward_probability'] = np.where(left, matched.reward_probabilityL, matched.reward_probabilityR)
        speed_time, speed = recording.signal('speed', domain='behavior')
        speed_time = speed_time - float(recording.info['origin_s'])
        speed = np.abs(np.asarray(speed).reshape(-1))
    # Samples are uniform at 100 Hz; averaging absolute velocity gives speed.
    np.testing.assert_allclose(np.diff(speed_time), .01, atol=1e-6)
    assert np.isfinite(speed).all()
    onset = events.onset_s.to_numpy()
    begin, end = np.searchsorted(speed_time, onset), np.searchsorted(speed_time, onset + 3)
    assert ((end - begin >= 299) & (end - begin <= 301)).all()
    cumulative = np.r_[0, np.cumsum(speed)]
    events['running_speed_cm_s'] = (cumulative[end] - cumulative[begin]) / (end - begin)
    # Multiple bouts contribute equally within their trial, as in the PCA inputs.
    trials['running_speed_cm_s'] = events.groupby('trial_index').running_speed_cm_s.mean().reindex(trials.trial_index).to_numpy()
    trials['population_rate_hz'] = rates.mean(axis=1)
    family = trials.loc[trials.condition.eq('left_reward')].set_index('condition_trial')
    window = int(cfg.block_trials)
    assert window % 2 == 1
    context = family[['reward_probability', 'running_speed_cm_s', 'population_rate_hz']].rolling(
        window, center=True, min_periods=window).mean().loc[scores.index]
    assert np.isfinite(context.to_numpy()).all()
    np.testing.assert_array_equal(family.loc[scores.index].trial_index,
                                  saved.groupby('condition_trial').trial_index.first().reindex(scores.index))
    # Independently check the raw rates against the existing non-overlapping blocks.
    block_scores = pd.read_csv(output / 'block_pc_scores.csv').query('condition == "left_reward"')
    block_scores = block_scores.loc[block_scores.unit_id.isin(ids)]
    membership = pd.read_csv(resolve(cfg.output) / 'block_trial_membership.csv').query('condition == "left_reward"')
    for block_id, block in block_scores.groupby('block_id'):
        selected = pd.Index(trials.trial_index).get_indexer(membership.loc[membership.block_id.eq(block_id), 'trial_index'])
        assert len(selected) == window and (selected >= 0).all()
        observed = pd.Series(rates[selected].mean(axis=0), index=ids)
        np.testing.assert_allclose(observed.loc[block.unit_id], block.response_rate_hz, atol=1e-8)

    context['pc1_mean'] = scores.mean(axis=1)
    context['pc1_sd'] = scores.std(axis=1, ddof=1)
    context['n_neurons'] = scores.notna().sum(axis=1)
    for source_column, target, low, high in [
            ('running_speed_cm_s', 'running_speed_scaled', 0, 1),
            ('population_rate_hz', 'population_rate_scaled', -1, 1)]:
        values = context[source_column]
        span = values.max() - values.min()
        if span <= 0:
            raise ValueError(f'Cannot min–max scale constant {source_column}')
        context[target] = low + (high - low) * (values - values.min()) / span
        print(f'{source_column}: {values.min():.4g}–{values.max():.4g} mapped to {low}–{high}.')
    if cluster_target_neurons is not None:
        original = pd.read_csv(output / 'left_reward_pc1_mean_behavior.csv').set_index('condition_trial')
        behavior_columns = ['reward_probability', 'running_speed_cm_s', 'running_speed_scaled']
        np.testing.assert_allclose(context[behavior_columns], original.loc[context.index, behavior_columns])
        output = output / 'left_reward_correlated_group'
        output.mkdir(exist_ok=True)
        group_membership.to_csv(output / 'selected_neurons.csv', index=False)
        group_summary.to_csv(output / 'selection_summary.csv', index=False)
    fig, axes = plt.subplots(4, 1, figsize=(13, 8), sharex=True,
                             gridspec_kw={'height_ratios': [1, 2.2, 1, 1]})
    fig.subplots_adjust(left=.16, right=.98, bottom=.10, top=.98, hspace=.16)
    x = context.index.to_numpy()
    axes[0].plot(x, context.reward_probability, color='#ad7c16', lw=1.6)
    axes[0].set(ylabel='Reward\nprobability', ylim=(0, 1), yticks=[0, .5, 1])
    axes[1].fill_between(x, context.pc1_mean-context.pc1_sd, context.pc1_mean+context.pc1_sd,
                         color='#365d81', alpha=.22, lw=0, label='±1 SD across neurons')
    mean_label = 'Mean PC1' if cluster_target_neurons is None else f'Mean PC1 · {len(ids)} neurons'
    axes[1].plot(x, context.pc1_mean, color='#365d81', lw=1.8, label=mean_label)
    axes[1].axhline(0, color='#666666', lw=.65, zorder=0)
    axes[1].set_ylabel('PC1 position')
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles[::-1], labels[::-1], loc='upper right', frameon=False, ncol=2, fontsize=10)
    axes[2].plot(x, context.running_speed_scaled, color='#3c8663', lw=1.5)
    axes[2].set(ylabel='Running speed\n(scaled 0–1)', ylim=(0, 1), yticks=[0, .5, 1])
    axes[3].plot(x, context.population_rate_scaled, color='#8b5593', lw=1.5)
    axes[3].set(ylabel='Population\nfiring rate\n(scaled −1–1)', ylim=(-1, 1), yticks=[-1, 0, 1],
                xlabel='Left-reward trial number · chronological')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlim(x[0], x[-1])
        ax.tick_params(labelsize=11)
        ax.yaxis.label.set_size(12)
        ax.yaxis.label.set_rotation(0)
        ax.yaxis.label.set_horizontalalignment('right')
        ax.yaxis.label.set_verticalalignment('center')
        ax.yaxis.set_label_coords(-.065, .5)
    axes[3].xaxis.label.set_size(13)
    path = output / 'left_reward_pc1_mean_behavior.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    context.to_csv(output / 'left_reward_pc1_mean_behavior.csv', index_label='condition_trial')
    print(f'Saved {path}; SD uses {context.n_neurons.min()}–{context.n_neurons.max()} finite scores per window.')


def plot_paired_responses(cfg, bin_size_ms):
    """Plot actual baseline-subtracted Hz in paired within-neuron PC1 tails."""
    source = resolve(cfg.output) / f'within_neuron_pca_{bin_size_ms:g}ms'
    output = source / 'left_reward_correlated_group'
    ids = pd.read_csv(output / 'selected_neurons.csv').unit_id.to_numpy()
    curves = pd.read_csv(source / 'observed_low_high_responses.csv')
    curves = curves.loc[curves.condition.eq('left_reward') & curves.unit_id.isin(ids)].copy()
    membership = pd.read_csv(source / 'low_high_block_membership.csv')
    membership = membership.loc[membership.condition.eq('left_reward') & membership.unit_id.isin(ids)].copy()
    blocks = pd.read_csv(source / 'block_pc_scores.csv').query('condition == "left_reward"').reset_index(drop=True)
    fraction = float(cfg.pc_tail_fraction)
    assert 0 < fraction <= .5 and len(ids) == len(set(ids))
    times = [np.sort(curves.loc[curves.alignment.eq(name), 'time_s'].unique()) for name in ['Onset', 'Offset']]
    for time in times:
        np.testing.assert_allclose(np.diff(time), bin_size_ms/1000)
    # Restore the cached observed vectors' original units, without a PCA reconstruction.
    with np.load(source / 'cache/left_reward_pca.npz') as cached:
        np.testing.assert_array_equal(cached['unit_id'], blocks.unit_id)
        np.testing.assert_array_equal(cached['block_id'], blocks.block_id)
        scale = np.concatenate([np.full(len(t), np.sqrt(len(t))) for t in times])
        observed_hz = cached['normalized_vectors'] * blocks.response_magnitude_hz.to_numpy()[:, None] * scale
    neuron_curves = {}
    for group in ['Low', 'High']:
        segments = []
        for alignment, time in zip(['Onset', 'Offset'], times):
            selected = curves.loc[curves.group.eq(group) & curves.alignment.eq(alignment)]
            table = selected.pivot(index='unit_id', columns='time_s', values='delta_rate_hz')
            assert set(table.index) == set(ids)
            segments.append(table.loc[ids, time].to_numpy())
        neuron_curves[group] = np.concatenate(segments, axis=1)
        assert np.isfinite(neuron_curves[group]).all()
    for row, uid in enumerate(ids):
        unit_blocks = blocks.loc[blocks.unit_id.eq(uid)]
        ordered = unit_blocks.sort_values('pc1', kind='stable')
        count = max(1, int(len(ordered)*fraction))
        low_blocks = membership.loc[membership.unit_id.eq(uid) & membership.group.eq('Low'), 'block_id']
        high_blocks = membership.loc[membership.unit_id.eq(uid) & membership.group.eq('High'), 'block_id']
        assert not set(low_blocks) & set(high_blocks)
        for group, expected in [('Low', ordered.iloc[:count]), ('High', ordered.iloc[-count:])]:
            members = membership.loc[membership.unit_id.eq(uid) & membership.group.eq(group)]
            assert set(members.block_id) == set(expected.block_id) and len(members) == count
            np.testing.assert_allclose(members.set_index('block_id').loc[expected.block_id, 'pc1_score'], expected.pc1)
            assert curves.loc[curves.unit_id.eq(uid) & curves.group.eq(group), 'n_blocks'].eq(count).all()
            np.testing.assert_allclose(neuron_curves[group][row], observed_hz[expected.index].mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(neuron_curves['High'].mean(axis=0)-neuron_curves['Low'].mean(axis=0),
                               (neuron_curves['High']-neuron_curves['Low']).mean(axis=0), atol=1e-12)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.17, top=.88, wspace=.15)
    split = len(times[0])
    summaries = []
    for group, color in [('Low', '#d64b36'), ('High', '#2878b5')]:
        mean = neuron_curves[group].mean(axis=0)
        sd = neuron_curves[group].std(axis=0, ddof=1)
        for ax, alignment, time, segment in zip(axes, ['Onset', 'Offset'], times, [slice(0, split), slice(split, None)]):
            ax.plot(time, mean[segment], color=color, lw=2, label=f'{group} PC1')
            ax.fill_between(time, mean[segment]-sd[segment], mean[segment]+sd[segment], color=color, alpha=.18, lw=0)
            summaries.extend(dict(group=group, alignment=alignment, time_s=t, mean_delta_rate_hz=m,
                                  sd_delta_rate_hz=s, n_neurons=len(ids))
                             for t, m, s in zip(time, mean[segment], sd[segment]))
    for ax, alignment, time in zip(axes, ['onset', 'offset'], times):
        ax.axhline(0, color='#888888', lw=.8, zorder=0)
        ax.axvline(0, color='#555555', ls='--', lw=1.2, zorder=0)
        ax.set(xlabel=f'Time from bout {alignment} (s)',
               xlim=(time[0]-bin_size_ms/2000, time[-1]+bin_size_ms/2000))
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=11)
        ax.xaxis.label.set_size(12)
    axes[0].set_ylabel('Firing-rate change from baseline (Hz)', fontsize=12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=False, fontsize=12)
    path = output / 'left_reward_pc1_paired_onset_offset_responses.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / 'paired_response_mean_sd.csv', index=False)
    membership.to_csv(output / 'paired_response_block_membership.csv', index=False)
    print(f'Saved {path}; same {len(ids)} neurons, equal weights, lowest/highest {fraction:.0%} within neuron; shading ±1 SD.')
