"""Population spectral evidence and identified single-unit examples."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def draw(table, details, cfg, output):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = cfg.cell_type_colors
    ordered = table.assign(type_order=table.label.map({'D1': 0, 'D2': 1})).sort_values(
        ['type_order', 'peak_period_minutes', 'global_unit_id'])
    maximum = table.duration_minutes.max() / cfg.minimum_cycles
    periods = np.geomspace(cfg.minimum_period_minutes, maximum, 220)
    heatmap = []
    for unit in ordered.itertuples():
        spectrum = details[unit.global_unit_id]['full']
        heatmap.append(np.interp(periods, spectrum['periods'][::-1], spectrum['ratios'][::-1],
                                 left=np.nan, right=np.nan))
    fig = plt.figure(figsize=(14.5, 9))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], left=.07, right=.97,
                           bottom=.09, top=.92, wspace=.28, hspace=.38)
    left = grid[:, 0].subgridspec(1, 3, width_ratios=[.025, 1, .035], wspace=.13)
    strip, ax, color_ax = [fig.add_subplot(left[0, i]) for i in range(3)]
    n = len(ordered)
    strip.imshow(np.array([to_rgba(colors[label]) for label in ordered.label])[:, None],
                 origin='upper', aspect='auto', extent=[0, 1, n, 0])
    count_d1 = int(ordered.label.eq('D1').sum())
    strip.set(xticks=[], yticks=[count_d1 / 2, (count_d1 + n) / 2],
              yticklabels=[f'D1 ({count_d1})', f'D2 ({n-count_d1})'])
    strip.tick_params(length=0)
    for spine in strip.spines.values():
        spine.set_visible(False)
    period_edges = np.geomspace(periods[0] / np.sqrt(periods[1]/periods[0]),
                               periods[-1] * np.sqrt(periods[-1]/periods[-2]), len(periods)+1)
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('#ededed')
    mesh = ax.pcolormesh(period_edges, np.arange(n+1), np.ma.masked_invalid(heatmap),
                         cmap=cmap, norm=LogNorm(.1, 20), shading='flat')
    ax.axhline(count_d1, color='white', lw=1)
    for row, unit in enumerate(ordered.itertuples()):
        if unit.full_pass:
            ax.scatter(unit.peak_period_minutes, row+.5, s=34 if unit.repeated_pass else 13,
                       marker='*' if unit.repeated_pass else 'o',
                       facecolor='none', edgecolor='cyan', linewidth=.8)
    ticks = [value for value in [3, 4, 6, 9, 12, 18] if value <= maximum]
    ax.set(xscale='log', ylim=(n, 0), yticks=[], xlabel='Candidate period (min)',
           title=f'{n} units · sorted by best period')
    ax.set_xticks(ticks, [str(value) for value in ticks])
    ax.minorticks_off()
    bar = fig.colorbar(mesh, cax=color_ax, ticks=[.1, .3, 1, 3, 10, 20])
    bar.set_ticklabels(['0.1', '0.3', '1', '3', '10', '20'])
    bar.set_label('Spectral power / fitted noise background')

    evidence = fig.add_subplot(grid[0, 1])
    halves = fig.add_subplot(grid[1, 1])
    for unit in table.itertuples():
        color = colors[unit.label]
        marker = '*' if unit.repeated_pass else 'o'
        kwargs = dict(s=105 if unit.repeated_pass else 32, marker=marker,
                      facecolor=color if unit.full_pass else 'none', edgecolor=color,
                      alpha=1 if unit.full_pass else .4, linewidth=.8)
        halves.scatter(unit.first_half_period_minutes, unit.second_half_period_minutes, **kwargs)
    ranked = table.sort_values('p_full')
    ranks = np.arange(1, len(ranked)+1)
    evidence.scatter(ranks, ranked.p_full, c=[colors[label] for label in ranked.label],
                      s=20, alpha=.75, linewidth=0)
    sensitivity = table.sort_values('sensitivity_p')
    evidence.scatter(ranks, sensitivity.sensitivity_p, facecolors='none',
                      edgecolors=[colors[label] for label in sensitivity.label],
                      s=24, alpha=.65, linewidth=.8)
    evidence.plot(ranks, cfg.fdr*ranks/len(ranked), color='#555555', ls='--', lw=1,
                   label='BH threshold (5% FDR)')
    evidence.set(xscale='log', yscale='log', xlabel='Unit rank by evidence',
                  ylabel='Period-search p-value', title='Across-neuron significance · bin-size check')
    evidence.grid(axis='y', alpha=.15)
    handles = [Patch(facecolor=colors[label], label=label) for label in ['D1', 'D2']]
    handles.extend([Line2D([], [], marker='o', color='none', markerfacecolor='#555555', label='30-s bins'),
                    Line2D([], [], marker='o', color='none', markeredgecolor='#555555',
                           markerfacecolor='none', label='15-s bins')])
    handles.append(Line2D([], [], color='#555555', ls='--', label='5% FDR threshold'))
    evidence.legend(handles=handles, frameon=False, loc='lower right', fontsize=9, ncol=2)
    line = np.linspace(cfg.minimum_period_minutes, maximum, 100)
    halves.fill_between(line, line/cfg.period_agreement_ratio, line*cfg.period_agreement_ratio,
                         color='#eeeeee', zorder=0)
    halves.plot(line, line, color='#777777', lw=1, ls='--', zorder=0)
    halves.set(xlim=(cfg.minimum_period_minutes-.4, maximum+.4),
               ylim=(cfg.minimum_period_minutes-.4, maximum+.4),
               xlabel='First-half period (min)', ylabel='Second-half period (min)',
               title='Does the period repeat?')
    handles = [Line2D([], [], marker='o', color='none', markeredgecolor='#555555',
                       markerfacecolor='none', label=f'Not supported ({(~table.full_pass).sum()})'),
               Line2D([], [], marker='o', color='none', markerfacecolor='#555555',
                       label=f'Full recording only ({(table.full_pass & ~table.repeated_pass).sum()})'),
               Line2D([], [], marker='*', color='none', markerfacecolor='#555555', markersize=10,
                       label=f'Repeated in both halves ({table.repeated_pass.sum()})')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.56, 1.005), ncol=3,
                frameon=False, fontsize=10, title='Primary analysis · 30-s bins')
    fig.savefig(output / 'periodicity_population.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)

    selected = table.head(int(cfg.example_count))
    fig, axes = plt.subplots(len(selected), 2, figsize=(15, 2.3*len(selected)), squeeze=False,
                              gridspec_kw={'width_ratios': [1.8, 1]})
    fig.subplots_adjust(left=.07, right=.97, bottom=.055, top=.915, hspace=.72, wspace=.25)
    for row, unit in enumerate(selected.itertuples()):
        detail = details[unit.global_unit_id]
        rates, full = detail['rates'], detail['full']
        time = (np.arange(len(rates))+.5)*cfg.bin_seconds/60
        color = colors[unit.label]
        ax, spectrum_ax = axes[row]
        ax.plot(time, rates, color=color, alpha=.32, lw=.8)
        # Two adjacent 30-second bins: a one-minute display average, not test input.
        ax.plot((time[:-1]+time[1:])/2, (rates[:-1]+rates[1:])/2, color=color, lw=1.15)
        ax.plot(time, detail['fit'], color='#222222', lw=1, ls='--')
        ax.axvline(len(rates)//2*cfg.bin_seconds/60, color='#999999', lw=.8, ls=':')
        state = 'both halves' if unit.repeated_pass else 'full only' if unit.full_pass else 'not supported'
        if not unit.full_pass and unit.sensitivity_q <= cfg.fdr:
            state = 'bin-dependent candidate'
        title = (f'{unit.label} · {unit.animal} · {str(unit.session)[:10]} · unit {unit.id} · {unit.decoder_label.upper()}\n'
                 f'Period {unit.peak_period_minutes:.1f} min · q(30s)={unit.q_full:.3g}, q(15s)={unit.sensitivity_q:.3g} · {state}')
        ax.set(ylabel='Rate (Hz)', xlim=(0, unit.duration_minutes))
        ax.set_title(title, loc='left', fontsize=10)
        ax.grid(axis='y', alpha=.15)
        spectrum_ax.plot(full['periods'], full['ratios'], color=color, lw=1.5)
        spectrum_ax.axhline(full['threshold95'], color='#555555', ls='--', lw=.9)
        for part, style in [('first', ':'), ('second', '-.')]:
            spectrum = detail[part]
            spectrum_ax.plot(spectrum['periods'], spectrum['ratios'], color='#888888',
                              lw=.8, ls=style, alpha=.85)
        spectrum_ax.axvline(unit.peak_period_minutes, color=color, alpha=.4, lw=.8)
        spectrum_ax.set(xlim=(cfg.minimum_period_minutes, maximum),
                         ylabel='Power / background',
                         title=f'Half periods: {unit.first_half_period_minutes:.1f}, {unit.second_half_period_minutes:.1f} min')
        spectrum_ax.set_title(spectrum_ax.get_title(), fontsize=10)
        spectrum_ax.grid(axis='y', alpha=.15)
        if row == len(selected)-1:
            ax.set_xlabel('Recording time (min)')
            spectrum_ax.set_xlabel('Period (min)')
    handles = [Line2D([], [], color='#777777', lw=1.5, label='1-min display mean'),
               Line2D([], [], color='#222222', ls='--', label='Trend + best sinusoid'),
               Line2D([], [], color='#555555', ls='--', label='95% null maximum (spectrum)'),
               Line2D([], [], color='#888888', ls=':', label='First half'),
               Line2D([], [], color='#888888', ls='-.', label='Second half')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .995), ncol=3,
                fontsize=10, frameon=False)
    fig.savefig(output / 'periodicity_examples.png', dpi=cfg.figure.dpi, facecolor='white')
    plt.close(fig)
