"""Raw task response codes and left-plus-right licks in [trial start, stop)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.data.recording import Recording


def run(cfg):
    paths = sorted(resolve(cfg.recording_root).glob('*.h5'))
    if not paths:
        raise ValueError('No recordings found')
    tables, summaries = [], []
    for path in paths:
        with Recording(path) as recording:
            trials = recording.trials
            start, stop = trials.start_time.to_numpy(), trials.stop_time.to_numpy()
            response = trials.animal_response.to_numpy()
            if not np.isin(response, [0, 1, 2]).all():
                raise ValueError(f'Unknown response codes in {path.name}')
            if not np.isfinite(np.r_[start, stop]).all() or np.any(stop <= start):
                raise ValueError(f'Invalid trial boundaries in {path.name}')
            if np.any(start[1:] < stop[:-1]):
                raise ValueError(f'Overlapping trials in {path.name}')
            covered = np.zeros(len(trials), bool)
            for low, high in recording.intervals('behavior'):
                covered |= (start >= low) & (stop <= high)
            if not covered.all():
                raise ValueError(f'Incomplete trial coverage in {path.name}')
            if recording.opto_start is not None and np.any(stop > recording.opto_start):
                raise ValueError(f'A trial overlaps optotagging in {path.name}')
            session = f"{recording.info['animal']} · {recording.info['session'][:10]}"
            origin = float(recording.info['origin_s'])
            table = pd.DataFrame(dict(session=session, trial_index=np.arange(len(trials)),
                                      trial_id=trials.id.to_numpy(), animal_response=response,
                                      no_response=response == 2, start_s=start-origin, stop_s=stop-origin))
            for side in ['left', 'right']:
                times = recording.events(side+'_lick')
                if not np.isfinite(times).all() or (np.diff(times) < 0).any():
                    raise ValueError(f'Invalid {side} lick times in {path.name}')
                counts = np.searchsorted(times, stop, side='left')-np.searchsorted(times, start, side='left')
                table[side+'_licks'] = counts
                # Independently verify every half-open interval against the stream.
                np.testing.assert_array_equal(counts, [np.count_nonzero((times >= a) & (times < b))
                                                       for a, b in zip(start, stop)])
            table['lick_count'] = table.left_licks+table.right_licks
            table['rewarded'] = trials.rewarded_historyL.eq(1).to_numpy() | trials.rewarded_historyR.eq(1).to_numpy()
            if (table.no_response & table.rewarded).any():
                raise ValueError(f'Unexpected reward on a nonresponse trial in {path.name}')
            table['outcome'] = np.where(table.no_response, 'No response',
                                         np.where(table.rewarded, 'Reward', 'Omission'))
            summaries.append(dict(session=session, total_trials=len(table),
                                  no_response_trials=int(table.no_response.sum()),
                                  no_response_percent=100*table.no_response.mean(),
                                  zero_lick_trials=int(table.lick_count.eq(0).sum()),
                                  no_response_with_licks=int((table.no_response & table.lick_count.gt(0)).sum()),
                                  mean_licks=table.lick_count.mean(), median_licks=table.lick_count.median(),
                                  q25_licks=table.lick_count.quantile(.25), q75_licks=table.lick_count.quantile(.75),
                                  min_licks=table.lick_count.min(), max_licks=table.lick_count.max(),
                                  source=str(path)))
            tables.append(table)
    trials, summary = pd.concat(tables, ignore_index=True), pd.DataFrame(summaries)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output/'trial_lick_counts.csv', index=False)
    summary.to_csv(output/'session_summary.csv', index=False)
    OmegaConf.save(cfg, output/'config.yaml')
    draw(trials, summary, cfg, output/'licks_per_trial_by_session.png')
    print(summary.drop(columns='source').round(3).to_string(index=False))
    print(f'Saved {output}', flush=True)


def draw(trials, summary, cfg, path):
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(12, 8), layout='constrained')
    rng = np.random.default_rng(int(cfg.seed))
    colors = {'Reward': '#23865d', 'Omission': '#bd7031', 'No response': '#6876ad'}
    for i, session in enumerate(summary.session):
        part = trials.loc[trials.session.eq(session)]
        y = i+rng.uniform(-.23, .23, len(part))
        for outcome, color in colors.items():
            selected = part.outcome.eq(outcome).to_numpy()
            ax.scatter(part.lick_count.to_numpy()[selected], y[selected], s=9,
                       color=color, alpha=.35, edgecolors='none', zorder=2)
        ax.boxplot([part.lick_count], positions=[i], vert=False, widths=.55,
                   whis=(5, 95), showfliers=False, manage_ticks=False,
                   medianprops=dict(color='#111827', lw=2), boxprops=dict(color='#111827', lw=1.2),
                   whiskerprops=dict(color='#111827', lw=1.2), capprops=dict(color='#111827', lw=1.2),
                   zorder=3)
    handles = [Line2D([], [], marker='o', ls='', color=color, label=outcome, markersize=6)
               for outcome, color in colors.items()]
    ax.legend(handles=handles, loc='upper right', frameon=True, framealpha=.95)
    ax.set(yticks=np.arange(len(summary)), yticklabels=summary.session,
           xlabel='Number of licks per trial (left + right)', ylabel='Session',
           title='Licks per trial across sessions', xlim=(-1, trials.lick_count.max()+2))
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e5e7eb')
    fig.savefig(path, dpi=200)
    plt.close(fig)
