"""Comparable per-epoch population, individual-trial, and loss figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from src.experiments.reconstruction.pooled_data import CONDITIONS


def write_gallery(output, epochs, sessions, *, title=None, description=None, diagnostic_note=None):
    from html import escape
    import json
    settings = json.dumps(dict(epochs=list(epochs), sessions=list(sessions)))
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pooled neuron and trial reconstruction</title>
<style>body{font:16px system-ui,sans-serif;color:#172033;margin:30px auto;max-width:1500px;padding:0 24px;background:#f8fafc}
h1{font-size:26px;margin-bottom:6px}p{max-width:1000px;line-height:1.5}nav{display:flex;flex-wrap:wrap;gap:16px;align-items:center;padding:18px;background:white;border:1px solid #dbe2ea;position:sticky;top:0;z-index:2}
select,button{font:inherit;padding:7px;border:1px solid #aab8c7;border-radius:5px;background:white}figure{margin:20px 0;background:white;border:1px solid #dbe2ea;padding:12px}img{width:100%;height:auto}a{color:#1d4ed8}#epochs{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}#epochs a{padding:6px 10px;background:#e2e8f0;border-radius:5px}.caption{font-size:14px;color:#475569}</style>
<h1>Pooled static neuron embeddings + shared trial latents</h1>
<p>Five recordings · all eligible trials used for training · no per-neuron lookup parameters.
The same static embedding is used across a neuron's trials. Both latent spaces use reconstruction-aware geometry.</p>
<nav><label>Recording <select id="session"></select></label><label>Epoch <select id="epoch"></select></label>
<label>Figure <select id="kind"><option value="trial_responses">Trial response heatmaps</option><option value="single_trials">Individual response curves</option><option value="population">Population condition averages</option></select></label>
<button id="previous">← Previous epoch</button><button id="next">Next epoch →</button><a id="download">Open PNG</a></nav>
<div id="epochs"></div><figure><img id="figure" alt="Observed and reconstructed neural responses"><figcaption class="caption">Green: bout onset. Purple: bout offset (20-trial mean in heatmaps). Heatmaps use 5-trial means for display; individual-curve plots are unaveraged. Colors use baseline-relative changes divided by a fixed neuron scale.</figcaption></figure>
<h2>Loss and reconstruction diagnostics</h2><figure><img src="loss_curves.png" alt="Training loss and reconstruction diagnostics"></figure>
<p class="caption">Fixed-mask diagnostics on familiar trials; these are not held-out-trial generalization scores. All quantitative errors use unsmoothed response bins. Geometry starts after the first warmup epoch.</p>
<p><a href="training_history.csv">Epoch metrics CSV</a> · <a href="recordings.csv">Cohort CSV</a> · <a href="config.yaml">Run configuration</a></p>
<script>const data=SETTINGS;const session=document.getElementById('session'),epoch=document.getElementById('epoch'),kind=document.getElementById('kind');
for(const s of data.sessions)session.add(new Option(s,s));for(const e of data.epochs)epoch.add(new Option(e,e));epoch.value=data.epochs.at(-1);
function update(){const path=`epochs/epoch_${epoch.value.padStart(2,'0')}/${session.value}_${kind.value}.png`;document.getElementById('figure').src=path;document.getElementById('download').href=path;document.title=`Epoch ${epoch.value} · ${session.value} · Reconstruction`;}
for(const control of [session,epoch,kind])control.onchange=update;
document.getElementById('previous').onclick=()=>{epoch.selectedIndex=Math.max(0,epoch.selectedIndex-1);update()};document.getElementById('next').onclick=()=>{epoch.selectedIndex=Math.min(epoch.options.length-1,epoch.selectedIndex+1);update()};
for(const e of data.epochs){const a=document.createElement('a');a.href=`epochs/epoch_${String(e).padStart(2,'0')}/2024-12-10_trial_responses.png`;a.textContent=`Epoch ${e}`;a.onclick=ev=>{ev.preventDefault();epoch.value=e;update()};document.getElementById('epochs').append(a)}update();</script></html>'''
    if title is not None:
        page = page.replace('Pooled static neuron embeddings + shared trial latents', escape(title))
        page = page.replace('Pooled neuron and trial reconstruction', escape(title))
    if description is not None:
        page = page.replace('Five recordings · all eligible trials used for training · no per-neuron lookup parameters.',
                            escape(description))
    if diagnostic_note is not None:
        page = page.replace('Fixed-mask diagnostics on familiar trials; these are not held-out-trial generalization scores.',
                            escape(diagnostic_note))
    (output / 'index.html').write_text(page.replace('SETTINGS', settings))


def loss_plot(history, output, *, title='Five recordings · pooled static neuron embeddings + trial latents'):
    table = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    groups = [(['total_loss', 'reconstruction_loss', 'diagnostic_mse'], 'Total objective and response error'),
              (['contrastive_loss'], 'NuCLR identity loss'),
              (['trial_geometry_loss', 'neuron_geometry_loss'], 'Reconstruction-aware geometry losses'),
              (['trial_variation_r2', 'temporal_shape_r2', 'trial_rate_r2'], 'Trial variability reconstruction R²'),
              (['trial_shuffle_cost', 'neuron_shuffle_cost', 'trial_mean_cost'], 'Error increase after code substitution'),
              (['trial_geometry_accuracy', 'neuron_geometry_accuracy'], 'Geometry ranking agreement')]
    if 'trial_neighbor_loss' in table:
        groups[2] = (['trial_neighbor_loss', 'neuron_neighbor_loss'], 'Direct donor reconstruction losses')
    if 'contrastive_loss' not in table:
        groups[1] = (['infrequent_trial_variation_r2', 'other_trial_variation_r2'],
                     'Trial variation: infrequent vs other responses')
    for ax, (columns, panel_title) in zip(axes.flat, groups):
        for name in columns:
            if name in table:
                ax.plot(table.epoch, table[name], marker='o', ms=3, label=name.replace('_', ' '))
        ax.set(title=panel_title, xlabel='Epoch')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=15)
    fig.savefig(output / 'loss_curves.png', dpi=150)
    plt.close(fig)


def response_plots(cfg, key, record, prediction, epoch, output):
    observed = record['targets'].numpy()
    trials, units = record['trials'], record['units']
    held_out = 'split' in trials and trials.split.eq('validation').all()
    cohort = ' · Held-out trials' if held_out else ''

    def display_mean(values, rows, width):
        table = pd.DataFrame(values)
        if held_out:
            # Separate held-out blocks may be minutes apart; never smooth across them.
            groups = trials.time_segment.iloc[rows].to_numpy()
            return table.groupby(groups, sort=False).transform(
                lambda column: column.rolling(width, center=True, min_periods=1).mean()).to_numpy()
        return table.rolling(width, center=True, min_periods=1).mean().to_numpy()
    directory = output / 'epochs' / f'epoch_{epoch:02d}'
    directory.mkdir(parents=True, exist_ok=True)
    order = np.argsort(-units.mean_baseline_hz.to_numpy(), kind='stable')
    extent = [cfg.data.response_start_s, cfg.data.response_stop_s, len(units), 0]
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex=True, sharey=True)
    for column, condition in enumerate(CONDITIONS):
        rows = np.flatnonzero(trials.condition.eq(condition))
        for row, values in enumerate((observed, prediction)):
            ax = axes[row, column]
            image = ax.imshow(values[rows].mean(0)[order], aspect='auto', interpolation='nearest',
                              extent=extent, cmap='RdBu_r', vmin=-cfg.evaluation.color_limit,
                              vmax=cfg.evaluation.color_limit)
            ax.axvline(0, color='#16a34a', lw=1)
            ax.axvline(trials.bout_duration_s.iloc[rows].mean(), color='#7e22ce', lw=1)
            if row == 0:
                ax.set_title(condition.replace('_', ' · ').title() + f' ({len(rows)})')
            if column == 0:
                ax.set_ylabel(('Observed' if row == 0 else 'Reconstructed') + '\nNeuron rank by mean baseline rate')
                regions = units.iloc[order].ccf_acronym.map({'CP': 0, 'ACB': 1}).fillna(2).to_numpy()
                strip = ax.inset_axes([-.045, 0, .025, 1])
                strip.imshow(regions[:, None], cmap=ListedColormap(['#c99419', '#334b62', '#bbbbbb']),
                             vmin=0, vmax=2, aspect='auto', interpolation='nearest')
                strip.set_axis_off()
    fig.suptitle(f'{key} · Epoch {epoch}{cohort} · Condition-averaged population responses', fontsize=17)
    fig.supxlabel('Time from bout onset (s)')
    fig.subplots_adjust(left=.08, right=.91, top=.89, bottom=.09, wspace=.15, hspace=.12)
    fig.colorbar(image, cax=fig.add_axes([.935, .20, .012, .56]), label='Change from baseline / fixed neuron scale')
    fig.savefig(directory / f'{key}_population.png', dpi=150)
    plt.close(fig)

    if cfg.evaluation.get('example_units') is not None:
        selected = [int(np.flatnonzero(units.id.eq(u))[0]) for u in cfg.evaluation.example_units
                    if units.id.eq(u).any()]
    elif key == '2024-12-10':
        selected = [int(np.flatnonzero(units.id.eq(u))[0]) for u in cfg.evaluation.example_units_dec10
                    if units.id.eq(u).any()]
    else:
        selected = [int(order[i]) for i in np.linspace(0, max(0, len(order) - 1), 4, dtype=int)]
    fig, axes = plt.subplots(len(selected) * 2, 4, figsize=(16, 3.5 * len(selected)), sharex=True)
    for index, unit in enumerate(selected):
        for column, condition in enumerate(CONDITIONS):
            rows = np.flatnonzero(trials.condition.eq(condition))
            ends = display_mean(trials.bout_duration_s.iloc[rows].to_numpy(), rows,
                                cfg.evaluation.bout_end_average_trials).ravel()
            for kind, values in enumerate((observed, prediction)):
                ax = axes[index * 2 + kind, column]
                curve = display_mean(values[rows, unit], rows, cfg.evaluation.display_average_trials)
                image = ax.imshow(curve, extent=[extent[0], extent[1], len(rows) + .5, .5],
                                  aspect='auto', interpolation='nearest', cmap='RdBu_r',
                                  vmin=-cfg.evaluation.color_limit, vmax=cfg.evaluation.color_limit)
                ax.axvline(0, color='#16a34a', lw=1.3)
                ax.plot(ends, np.arange(len(rows)) + 1, color='#7e22ce', lw=1.3)
                if index == 0 and kind == 0:
                    ax.set_title(condition.replace('_', ' · ').title())
                if column == 0:
                    ax.set_ylabel(f'Unit {units.id.iloc[unit]} · {units.ccf_acronym.iloc[unit]}\n' +
                                  ('Observed' if kind == 0 else 'Reconstructed'))
    smoothing = 'Within-block ' if held_out else ''
    fig.suptitle(f'{key} · Epoch {epoch}{cohort} · Same static code across trials\n'
                 f'{smoothing}{cfg.evaluation.display_average_trials}-trial means for display; diagnostic errors use masked, unaveraged bins', fontsize=15)
    fig.supxlabel('Time from bout onset (s)')
    fig.subplots_adjust(left=.09, right=.91, top=.93, bottom=.05, hspace=.13, wspace=.15)
    fig.colorbar(image, cax=fig.add_axes([.935, .30, .012, .40]), label='Change from baseline / fixed neuron scale')
    fig.savefig(directory / f'{key}_trial_responses.png', dpi=130)
    plt.close(fig)

    times = np.linspace(extent[0], extent[1], observed.shape[-1], endpoint=False) + cfg.data.response_bin_s / 2
    fig, axes = plt.subplots(len(selected), 4, figsize=(16, 2.5 * len(selected)), sharex=True)
    for r, unit in enumerate(selected):
        for c, condition in enumerate(CONDITIONS):
            choices = np.flatnonzero(trials.condition.eq(condition))
            trial = choices[len(choices) // 2]
            ax = axes[r, c]
            ax.step(times, observed[trial, unit], where='mid', color='#64748b', lw=1, label='Observed')
            ax.plot(times, prediction[trial, unit], color='#e11d48', lw=1.8, label='Reconstructed')
            masked = record['diagnostic_mask'][trial, unit].numpy()
            ax.scatter(times[masked], observed[trial, unit, masked], s=10, color='#111827', label='Hidden bins', zorder=3)
            ax.axvline(0, color='#16a34a', lw=1)
            ax.axvline(trials.bout_duration_s.iloc[trial], color='#7e22ce', lw=1)
            ax.axhline(0, color='#aaaaaa', lw=.6)
            ax.set_title(f'{condition.replace("_", " · ")} · trial {int(trials.stored_trial_index.iloc[trial])}')
            if c == 0:
                ax.set_ylabel(f'Unit {units.id.iloc[unit]}\nScaled change')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'{key} · Epoch {epoch}{cohort} · Individual trials, no averaging', fontsize=16)
    fig.supxlabel('Time from bout onset (s)')
    fig.tight_layout(rect=[0, .025, 1, .96])
    fig.savefig(directory / f'{key}_single_trials.png', dpi=140)
    plt.close(fig)
