"""Immediate paired firing changes across onset/offset, without a duration fit.

The same ranked-neuron cohort is retained. Both events use matched trials and
equal windows before/after each event. Bouts shorter than a window are excluded
to avoid crossing the other bout boundary. Silent trials remain observations.
Restricted wild sign flips share a sign within ten original-trial blocks;
BH correction spans all tested neurons, outcomes, and events. Confidence
intervals resample those trial blocks and are pointwise, not FDR-adjusted.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.data.recording import Recording
from src.experiments.tuning.choice_bout_duration import bh_adjust


COLORS = {'D1-CP': '#7b3294', 'D2-CP': '#008837', 'D1-ACB': '#d18a16', 'D2-ACB': '#2878b5'}
CLASSES = ['Negative', 'No clear change', 'Positive']


def paired_block_statistics(difference, trial_indices, cfg, rng):
    """Return mean paired differences, pointwise block CIs, and null p-values."""
    shape = difference.shape[1:]
    flat = difference.reshape(len(difference), -1)
    unique, inverse, counts = np.unique(np.asarray(trial_indices)//int(cfg.dependence_block_trials),
                                        return_inverse=True, return_counts=True)
    sums = np.zeros((len(unique), flat.shape[1]))
    np.add.at(sums, inverse, flat)
    mean = flat.mean(0)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=int(cfg.bootstrap_samples))
    estimates = (weights @ sums)/(weights @ counts)[:, None]
    lower, upper = np.quantile(estimates, [.025, .975], axis=0)
    observed = abs(sums.sum(0))
    exceeds = np.zeros(flat.shape[1], dtype=int)
    for start in range(0, int(cfg.null_samples), 2000):
        n = min(2000, int(cfg.null_samples)-start)
        signs = rng.choice([-1., 1.], size=(n, len(unique)))
        null = abs(signs @ sums)
        exceeds += np.sum(null >= observed[None, :]-1e-10, axis=0)
    p = (exceeds+1)/(int(cfg.null_samples)+1)
    return dict(mean=mean.reshape(shape), lower=lower.reshape(shape), upper=upper.reshape(shape),
                p=p.reshape(shape), blocks=len(unique))


def select_trials(trials, recording, width):
    selected = trials.loc[trials.status.eq('included')].copy()
    origin = float(recording.info['origin_s'])
    bounds = recording.intervals('behavior')-origin
    source_cues = recording.trials.goCue_start_time.to_numpy()-origin
    matched_cues = source_cues[selected.stored_trial_index.to_numpy(dtype=int)]
    np.testing.assert_allclose(matched_cues, selected.cue_s, rtol=0, atol=1e-7)
    cues = np.sort(source_cues[np.isfinite(source_cues)])
    # Use source timestamps on both sides of searchsorted: CSV round trips can
    # otherwise make the current cue appear to be the next cue.
    next_index = np.searchsorted(cues, matched_cues, side='right')
    next_cue = np.r_[cues, np.inf][next_index]
    covered = np.zeros(len(selected), bool)
    for low, high in bounds:
        covered |= (selected.onset_s.to_numpy()-width >= low) & (selected.offset_s.to_numpy()+width <= high)
    selected['response_status'] = np.select(
        [selected.duration_s.to_numpy() < width-1e-9, ~covered,
         selected.offset_s.to_numpy()+width > next_cue],
        ['bout_shorter_than_window', 'incomplete_event_windows', 'offset_window_crosses_next_cue'],
        default='included')
    return selected


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    width = float(cfg.event_window_s)
    if not np.isfinite(width) or width <= 0:
        raise ValueError('Event window must be positive')
    inventory = pd.read_csv(source/'recordings.csv')
    trials = pd.read_csv(source/'trial_bouts.csv')
    units = pd.read_csv(source/'units.csv')
    rankings = pd.read_csv(resolve(cfg.rankings))
    ranked = rankings.loc[rankings.status.eq('ranked'), ['session', 'unit_id', 'rank']]
    cohort = units.merge(ranked, on=['session', 'unit_id'], validate='one_to_one')
    cohort['cell_group'] = np.where(cohort.label.isin(['D1', 'D2']), cohort.label+'-'+cohort.ccf_acronym, 'Unlabeled')
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    cohort.to_csv(output/'units.csv', index=False)
    rng = np.random.default_rng(int(cfg.seed))
    records, selections = [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for rec in inventory.itertuples():
            neurons = cohort.loc[cohort.session.eq(rec.session)].reset_index(drop=True)
            with Recording(rec.source) as recording:
                if recording.identity != rec.source_identity:
                    raise ValueError(f'Source identity changed: {rec.session}')
                np.testing.assert_array_equal(recording.units.iloc[neurons.source_unit_row].id.to_numpy(), neurons.unit_id.to_numpy())
                selection = select_trials(trials.loc[trials.session.eq(rec.session)], recording, width)
                selections.append(selection)
                events = selection.loc[selection.response_status.eq('included')].reset_index(drop=True)
                origin = float(recording.info['origin_s'])
                anchors = events[['onset_s', 'offset_s']].to_numpy()+origin
                edges = anchors[:, :, None]+[-width, 0., width]
                rates = np.empty((len(events), len(neurons), 2, 2), float)
                for j, neuron in enumerate(neurons.itertuples()):
                    spikes = recording.spikes(int(neuron.source_unit_row))
                    rates[:, j] = np.diff(np.searchsorted(spikes, edges, side='left'), axis=-1)/width
            for outcome in ['reward', 'omission']:
                mask = events.outcome.eq(outcome).to_numpy()
                part = events.loc[mask]
                before, after = rates[mask, :, :, 0], rates[mask, :, :, 1]
                difference = after-before
                supported = (len(part) >= cfg.minimum_trials and
                             (part.stored_trial_index//cfg.dependence_block_trials).nunique() >= cfg.minimum_blocks)
                if not supported:
                    raise ValueError(f'Insufficient trials for {rec.session} {outcome}')
                result = paired_block_statistics(difference, part.stored_trial_index, cfg, rng)
                for j, neuron in enumerate(neurons.itertuples()):
                    for e, event in enumerate(['onset', 'offset']):
                        records.append(dict(session=rec.session, unit_id=neuron.unit_id,
                                            global_unit_id=neuron.global_unit_id, rank=neuron.rank,
                                            label=neuron.label, region=neuron.ccf_acronym,
                                            cell_group=neuron.cell_group, outcome=outcome, event=event,
                                            trials=len(part), blocks=result['blocks'],
                                            before_hz=before[:, j, e].mean(), after_hz=after[:, j, e].mean(),
                                            change_hz=result['mean'][j, e], lower_hz=result['lower'][j, e],
                                            upper_hz=result['upper'][j, e], p_value=result['p'][j, e]))
            print(f'{rec.session}: {len(neurons)} neurons, {len(events)} paired onset/offset trials', flush=True)
    metrics = pd.DataFrame(records)
    metrics['q_value'] = bh_adjust(metrics.p_value)
    metrics['response_class'] = np.where(metrics.q_value < cfg.fdr,
                                         np.where(metrics.change_hz > 0, 'Positive', 'Negative'), 'No clear change')
    metrics.to_csv(output/'neuron_event_responses.csv', index=False)
    pd.concat(selections, ignore_index=True).to_csv(output/'trial_selection.csv', index=False)
    summary_rows = []
    for (outcome, event), part in metrics.groupby(['outcome', 'event']):
        for group in ['All neurons', *COLORS, 'Unlabeled']:
            subset = part if group == 'All neurons' else part.loc[part.cell_group.eq(group)]
            for response in CLASSES:
                count = int(subset.response_class.eq(response).sum())
                summary_rows.append(dict(outcome=outcome, event=event, cell_group=group,
                                         response_class=response, neurons=count, total_neurons=len(subset),
                                         percent=100*count/len(subset) if len(subset) else np.nan))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output/'response_sign_distribution.csv', index=False)
    draw_distributions(summary, cohort, output)
    draw_effects(metrics, output)
    print(summary.loc[summary.cell_group.eq('All neurons')].to_string(index=False))
    print(f'Saved {output}', flush=True)


def draw_distributions(summary, cohort, output):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharey=True, layout='constrained')
    x = np.arange(3)
    for row, outcome in enumerate(['reward', 'omission']):
        for col, event in enumerate(['onset', 'offset']):
            ax = axes[row, col]
            for g, (group, color) in enumerate(COLORS.items()):
                part = summary.loc[summary.outcome.eq(outcome) & summary.event.eq(event) & summary.cell_group.eq(group)]
                part = part.set_index('response_class').loc[CLASSES]
                positions = x+(g-1.5)*.18
                bars = ax.bar(positions, part.percent, width=.17, color=color)
                for bar, count in zip(bars, part.neurons):
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                            str(count), ha='center', va='bottom', fontsize=9)
            ax.set(title=f'{outcome.title()} · bout {event}', xticks=x, xticklabels=CLASSES, ylim=(0, 112))
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e5e7eb')
            if col == 0:
                ax.set_ylabel('Neurons within cell group (%)')
    handles = [Line2D([], [], marker='s', ls='', color=color,
                       label=f'{group} (n={int(cohort.cell_group.eq(group).sum())})', markersize=9)
               for group, color in COLORS.items()]
    fig.legend(handles=handles, loc='outside upper center', ncol=4, frameon=False)
    fig.savefig(output/'response_signs_by_cell_type.png', dpi=200)
    plt.close(fig)


def draw_effects(metrics, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), layout='constrained', sharex=True, sharey=True)
    labeled = metrics.loc[metrics.cell_group.isin(COLORS)]
    values = labeled.pivot(index=['session', 'unit_id', 'cell_group', 'outcome'], columns='event', values='change_hz').reset_index()
    limit = max(1, abs(values[['onset', 'offset']].to_numpy()).max())*1.15
    for ax, outcome in zip(axes, ['reward', 'omission']):
        for group, color in COLORS.items():
            part = values.loc[values.outcome.eq(outcome) & values.cell_group.eq(group)]
            ax.scatter(part.onset, part.offset, color=color, s=55, edgecolors='white', linewidth=.6, label=group, alpha=.85)
        ax.axhline(0, color='#555555', lw=.9)
        ax.axvline(0, color='#555555', lw=.9)
        ax.set(title=outcome.title(), xlabel='Onset firing change (Hz)', xlim=(-limit, limit), ylim=(-limit, limit))
        ax.set_aspect('equal', adjustable='box')
        ax.grid(color='#e5e7eb', alpha=.6)
    axes[0].set_ylabel('Offset firing change (Hz)')
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(output/'onset_offset_changes_by_cell_type.png', dpi=200)
    plt.close(fig)
