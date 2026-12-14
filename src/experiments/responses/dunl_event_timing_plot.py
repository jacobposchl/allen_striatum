"""Raw-spike and frozen-DUNL displays for conditional event timing results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.experiments.responses.dunl_choice_alignment import event_counts


COLORS = {'Cue': '#8b64b0', 'Response': '#3183a3', 'Cue + response': '#3b9774',
          'Timing unresolved': '#b8aa88', 'No supported early modulation': '#b9b9b9',
          'Licking': '#c9893d', 'Outcome': '#bc5e75'}


def draw_summary(profiles, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout='constrained')
    names = ['Cue', 'Response', 'Cue + response', 'Timing unresolved', 'No supported early modulation']
    counts = profiles.timing_profile.value_counts().reindex(names, fill_value=0)
    ax = axes[0]
    ax.barh(np.arange(len(names)), counts, color=[COLORS[x] for x in names], height=.66)
    ax.set(yticks=np.arange(len(names)), yticklabels=['Cue', 'Response', 'Cue + response',
        'Event-related; timing unresolved', 'No supported early modulation'], xlabel='Number of neurons',
        title='Early response timing · 0–1 s', xlim=(0, max(counts.max()*1.15, 1)))
    ax.invert_yaxis()
    for i, n in enumerate(counts):
        ax.text(n+max(counts.max()*.015, .5), i, str(n), va='center', fontsize=10)
    names = ['Cue', 'Response', 'Licking', 'Outcome']
    columns = ['cue_supported', 'response_supported', 'licking_supported', 'outcome_supported']
    counts = profiles[columns].sum().to_numpy()
    ax = axes[1]
    ax.barh(np.arange(4), counts, color=[COLORS[x] for x in names], height=.66)
    ax.set(yticks=np.arange(4), yticklabels=['Cue · 0–1 s', 'Response · 0–1 s',
        'Later licking · 0–5 s', 'Reward / omission · 0–5 s'], xlabel='Number of neurons',
        title='Unique contributions · groups can overlap', xlim=(0, max(counts.max()*1.25, 1)))
    ax.invert_yaxis()
    for i, n in enumerate(counts):
        ax.text(n+max(counts.max()*.025, .5), i, f'{n} ({n/len(profiles):.1%})', va='center', fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='.92', lw=.6)
    fig.savefig(resolve(cfg.output)/'event_timing_summary.png', dpi=200)
    plt.close(fig)


def draw_animals(profiles, cfg):
    records = []
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout='constrained', sharey=True)
    animals = sorted(profiles.animal.unique())
    for ax, name in zip(axes, ['Cue', 'Response', 'Licking', 'Outcome']):
        for index, animal in enumerate(animals):
            part = profiles[profiles.animal.eq(animal)]
            n = int(part[name.lower()+'_supported'].sum())
            fraction = n/len(part)*100
            ax.barh(index, fraction, color=COLORS[name], height=.65)
            ax.text(fraction+.6, index, f'{n}/{len(part)}', va='center', fontsize=8)
            records.append(dict(animal=animal, association=name, neurons=n, total_neurons=len(part), percent=fraction))
        ax.set(yticks=np.arange(len(animals)), yticklabels=[str(a) for a in animals],
               xlabel='Neurons (%)', title=name)
        ax.set_xlim(0, max(55, ax.get_xlim()[1]*1.25))
    axes[0].invert_yaxis()
    fig.savefig(resolve(cfg.output)/'event_associations_by_animal.png', dpi=200)
    pd.DataFrame(records).to_csv(resolve(cfg.output)/'animal_event_counts.csv', index=False)
    plt.close(fig)


def load_example(unit, trials, cfg):
    local = trials[(trials.recording_file == unit.recording_file) & trials.split.eq('test')].sort_values('source_trial_row')
    path = resolve(cfg.recording_root)/(unit.recording_file+'.h5')
    edges = np.linspace(*cfg.window_s, round(np.diff(cfg.window_s)[0]/cfg.bin_size_s)+1)
    with Recording(path) as rec:
        _, eligible = selected_units(rec, unit_filters=cfg.unit_filters)
        source_row = eligible.set_index('global_unit_id').loc[unit.global_unit_id, 'source_unit_row']
        spikes = rec.spikes(int(source_row))
        raw = event_counts(spikes, local.goCue_start_time.to_numpy(), edges)/cfg.bin_size_s
        response = event_counts(spikes, local.choice_time.to_numpy(), edges)/cfg.bin_size_s
    path = resolve('results/cache/dunl_selected8/test_reconstructions.npz')
    with np.load(path) as cached:
        if str(cached['model_sha256']) != cfg.resolved.model_sha256:
            raise ValueError('DUNL reconstruction model hash mismatch')
        take = np.flatnonzero(cached['unit_index'] == unit.unit_index)
        lookup = pd.Series(take, index=cached['source_trial_row'][take])
        reconstructed = cached['rates'][lookup.loc[local.source_trial_row].to_numpy()]
    return local, raw, response, reconstructed, (edges[:-1]+edges[1:])/2


def draw_curves(ax, times, values, groups, names, colors):
    for group, name, color in zip(groups, names, colors):
        data = gaussian_filter1d(values[group], 1., axis=1)
        mean = data.mean(axis=0)
        error = data.std(axis=0, ddof=1)/np.sqrt(len(data))
        ax.plot(times, mean, color=color, lw=1.7, label=f'{name} (n={len(data)})')
        ax.fill_between(times, mean-error, mean+error, color=color, alpha=.15, lw=0)
    ax.axvline(0, color='.5', lw=.7, ls=':')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8, loc='upper right', handlelength=1.4)


def draw_timing_examples(profiles, tests, trials, cfg):
    choices = []
    early = tests[tests.comparison.eq('Early event modulation')].set_index('unit_index')
    for name in ['Cue', 'Response', 'Cue + response']:
        candidates = profiles[profiles.timing_profile.eq(name)].copy()
        candidates = candidates[candidates.unit_index.map(early.test_spikes) >= 100]
        if len(candidates):
            score = (candidates[['cue_bits_per_spike', 'response_bits_per_spike']].min(axis=1)
                if name == 'Cue + response' else candidates[name.lower()+'_bits_per_spike'])
            choices.append(candidates.loc[score.idxmax()])
    if not choices:
        return []
    fig, axes = plt.subplots(len(choices), 4, figsize=(14, 2.6*len(choices)), squeeze=False, layout='constrained')
    saved = []
    for row, unit in enumerate(choices):
        local, raw, response, recon, times = load_example(unit, trials, cfg)
        latency = local.response_latency_s.to_numpy()
        order = np.argsort(latency)
        take = (times >= -.3) & (times < 1.)
        extent = [-.3, 1, len(local)+.5, .5]
        vmax = max(5, float(np.percentile(np.r_[raw[:, take].ravel(), recon[:, take].ravel()], 98.5)))
        tag = unit.label.replace('Unlabeled', 'Untagged')
        for column, values, title in [(0, raw, 'Raw spikes'), (1, recon, 'DUNL reconstruction')]:
            ax = axes[row, column]
            im = ax.imshow(values[order][:, take], cmap='magma', interpolation='nearest', aspect='auto',
                vmin=0, vmax=vmax, extent=extent)
            ax.axvline(0, color='white', lw=.8, ls=':')
            ax.plot(latency[order], np.arange(1, len(local)+1), color='#62d5d3', lw=1)
            ax.set(xlabel='Time from cue (s)', title=title, xticks=[0, .5, 1])
            if column == 0:
                ax.set_ylabel(f'#{unit.unit_index} · {tag} · {unit.ccf_acronym}\n{unit.timing_profile}\nTrials ordered by response time', fontsize=9)
            else:
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, fraction=.045, pad=.025, label='Hz')
        groups = [latency <= np.quantile(latency, .33), latency >= np.quantile(latency, .67)]
        for column, values, event in [(2, raw, 'cue'), (3, response, 'response')]:
            ax = axes[row, column]
            draw_curves(ax, times, values, groups, ['Fast response', 'Slow response'], ['#3183a3', '#c87c40'])
            ax.set(xlim=(-.3, 1), xlabel=f'Time from {event} (s)', ylabel='Rate (Hz)',
                   title=f'Raw spikes · {event}-aligned', xticks=[0, .5, 1])
        saved.append(dict(unit_index=unit.unit_index, example=unit.timing_profile, test_trials=len(local)))
    fig.savefig(resolve(cfg.output)/'event_alignment_examples.png', dpi=200)
    plt.close(fig)
    return saved


def draw_later_examples(profiles, trials, cfg):
    choices = []
    for name in ['licking', 'outcome']:
        candidates = profiles[profiles[name+'_supported']]
        if len(candidates):
            choices.append((name, candidates.loc[candidates[name+'_bits_per_spike'].idxmax()]))
    if not choices:
        return []
    fig, axes = plt.subplots(len(choices), 3, figsize=(11.5, 2.9*len(choices)), squeeze=False, layout='constrained')
    saved = []
    for row, (name, unit) in enumerate(choices):
        local, raw, _, recon, times = load_example(unit, trials, cfg)
        if name == 'licking':
            values = local.later_licks.to_numpy()
            groups = [values <= np.quantile(values, .33), values >= np.quantile(values, .67)]
            names = ['Few later licks', 'Many later licks']
        else:
            groups = [local.condition.eq('Omission').to_numpy(), local.condition.eq('Reward').to_numpy()]
            names = ['Omission', 'Reward']
        colors = ['#69758c', '#be8b32']
        tag = unit.label.replace('Unlabeled', 'Untagged')
        for column, values, title in [(0, raw, 'Raw spikes'), (1, recon, 'DUNL reconstruction')]:
            ax = axes[row, column]
            draw_curves(ax, times, values, groups, names, colors)
            ax.set(xlim=(-.2, 5), xlabel='Time from cue (s)', ylabel='Rate (Hz)', title=title)
            if column == 0:
                ax.set_ylabel(f'#{unit.unit_index} · {tag} · {unit.ccf_acronym}\nRate (Hz)')
        with np.load(resolve(cfg.resolved.cache)/(unit.recording_file+'_full.npz')) as cached:
            index = np.flatnonzero(cached['unit_index'] == unit.unit_index)[0]
            np.testing.assert_array_equal(cached['source_trial_row'], local.source_trial_row)
            counts = cached['counts'][:, :, index]
            full = cached['prediction_Full'][:, :, index]
            reduced = cached['prediction_No '+name][:, :, index]
        take = times >= 0
        difference = (counts*np.log(np.maximum(full, 1e-12)/np.maximum(reduced, 1e-12))-full+reduced)[:, take].sum(axis=1)
        ax = axes[row, 2]
        ax.hist(difference, bins=18, color=COLORS[name.title()], alpha=.85)
        ax.axvline(0, color='.3', lw=.8, ls=':')
        ax.set(xlabel='Held-out log-likelihood gain per trial (nats)', ylabel='Number of trials',
            title=f'{name.title()} adds {unit[name+"_bits_per_spike"]:.3f} bits/spike')
        saved.append(dict(unit_index=unit.unit_index, example=name, test_trials=len(local)))
    fig.savefig(resolve(cfg.output)/'licking_outcome_examples.png', dpi=200)
    plt.close(fig)
    return saved


def draw(profiles, tests, trials, cfg):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 11})
    draw_summary(profiles, cfg)
    draw_animals(profiles, cfg)
    examples = draw_timing_examples(profiles, tests, trials, cfg)
    examples += draw_later_examples(profiles, trials, cfg)
    pd.DataFrame(examples).to_csv(resolve(cfg.output)/'example_neurons.csv', index=False)
