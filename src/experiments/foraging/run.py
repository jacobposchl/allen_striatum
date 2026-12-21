"""One bounded Penn Job per question. No cached spikes, inferred states, or fitted model inputs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import sys

for key in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import ACTIVE_H5_ROOT, require_compute
from src.data.recording import Recording
from src.data.unit_filters import load_unit_filters
from . import timing, history, consumption, cue, latency, transitions, stopping, cue_pairs
from . import preference, pause, isolated, gradient, cue_clock, overlap, scaling, vigor
from . import preparation, regional, transfer, anchors, laterality, movement
from . import alignment
from . import behavior, context, local_cue
from .checks import check_reference, self_test
from .contrasts import Contrasts
from .observations import Session

TASKS = {
    'context': (context, 'ACB', 'signed_hz',
                ['restricted', 'adjusted', 'earlier_change', 'absolute_post', 'joint_pairs']),
    'local_cue': (local_cue, 'ACB', 'signed_hz',
                  ['restricted', 'adjusted', 'earlier_change', 'absolute_post', 'joint_pairs']),
    'behavior': (behavior, None, None, []),
    'alignment': (alignment, 'ACB', alignment.METRIC,
                  ['clock', 'pre_clock', 'post_clock', 'swap_clock']),
    'movement': (movement, 'ACB', 'signed_hz', ['base', 'motor', 'pretrend', 'boundary', 'later_change']),
    'laterality': (laterality, 'all', 'signed_hz', ['ipsi_omit', 'contra_omit', 'omitted', 'rewarded']),
    'anchors': (anchors, 'all', 'signed_hz',
                ['left_omission', 'left_reward', 'right_omission', 'right_reward']),
    'transfer': (transfer, 'ACB', 'signed_hz',
                 ['observed', 'predicted', 'residual', 'sham', 'reversed_shape']),
    'regional': (regional, 'ACB', 'signed_hz', ['base', 'strict', 'first50', 'second50', 'base_lick']),
    'preparation': (preparation, 'ACB', 'signed_hz',
                    ['earlier', 'same', 'same_pre', 'same_post', 'same_change']),
    'scaling': (scaling, 'ACB', 'signed_hz', ['partial', 'antecedent', 'trimmed', 'cp_partial', 'paired_delta']),
    'vigor': (vigor, 'ACB', 'signed_hz', ['fast', 'slow', 'fast_minus_slow', 'response_only']),
    'overlap': (overlap, 'CP', 'signed_hz', ['local', 'latency', 'reward', 'previous_window', 'positive']),
    'gradient': (gradient, 'ACB', 'signed_hz', ['prior_trend', 'before', 'after', 'trend', 'region_delta']),
    'cue_clock': (cue_clock, 'ACB', 'signed_hz',
                  ['clock_0', 'clock_remote', 'clock_dip', 'clock_absolute', 'long_0']),
    'preference': (preference, 'CP', 'signed_hz', ['coming_early', 'coming', 'past', 'one_ahead']),
    'pause': (pause, 'ACB', 'signed_hz', ['earlier_change', 'before', 'after', 'rebound', 'alternate']),
    'isolated': (isolated, 'ACB', 'signed_hz', ['isolated', 'before', 'after', 'silent', 'prior_only']),
    'transitions': (transitions, 'CP', 'signed_hz',
                    ['previous_early', 'previous_late', 'previous_ramp', 'upcoming_ramp', 'unconditional']),
    'stopping': (stopping, 'ACB', 'signed_hz',
                 ['stop_change', 'pre_change', 'stop_before', 'stop_after', 'short_outcome']),
    'cue_pairs': (cue_pairs, 'ACB', 'signed_hz',
                  ['near_change', 'near_before', 'near_after', 'near_negative', 'strict_change']),
    'latency': (latency, 'all', 'lag_gain', ['first_lag', 'cue_lag', 'control_lag']),
    'timing': (timing, 'all', 'signed_hz', ['choice', 'raw', 'matched', 'long_choice', 'long_offset']),
    'history': (history, 'CP', 'product_hz2', ['prior', 'quiet', 'no_upcoming', 'upcoming']),
    'consumption': (consumption, 'ACB', 'signed_hz', ['recovery', 'suppression', 'offset', 'interior']),
    'cue': (cue, 'ACB', 'signed_hz', ['engagement', 'baseline', 'negative_time', 'quiet']),
}


def disk_guard(root, reserve):
    size = sum(p.stat().st_blocks * 512 for p in root.rglob('*') if not p.is_symlink())
    if size > 64_000_000 or shutil.disk_usage(root).free < reserve + 128_000_000:
        raise RuntimeError('Output budget or storage reserve breached')
    return size


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def check_cohort(units, trials):
    if len(units) != 856 or units.global_unit_id.duplicated().any():
        raise ValueError('Unexpected unit IDs or count')
    assert units.mouse.nunique() == 4 and units.session.nunique() == 11
    assert len(trials) == 5196 and trials.responded.sum() == 4795 and trials.rewarded.eq(1).sum() == 2226
    assert not trials.duplicated(['session', 'stored_trial_index']).any()
    counts = pd.crosstab(units.region, units.label).loc[['CP', 'ACB'], ['D1', 'D2', 'Unlabeled']]
    np.testing.assert_array_equal(counts.to_numpy(), [[81, 51, 526], [21, 9, 168]])
    assert units.sorting.eq('sua').sum() == 343
    assert (units.sorting.eq('mua') & units.label.ne('Unlabeled')).sum() == 141


def plot_mice(table, group, metric, names, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    fonts = {x.name for x in font_manager.fontManager.ttflist}
    font = 'Segoe UI' if 'Segoe UI' in fonts else 'DejaVu Sans'
    plt.rcParams.update({'font.family': font, 'font.size': 10, 'text.color': '#223648',
                         'axes.edgecolor': '#46596a', 'axes.labelcolor': '#223648',
                         'axes.spines.right': False, 'axes.spines.top': False,
                         'xtick.color': '#46596a', 'ytick.color': '#46596a'})
    selected = table.loc[(table.group == group) & (table.metric == metric) & table.test.isin(names)]
    labels = dict(choice='Adjusted', raw='Unadjusted', matched='Matched', long_choice='Long · first',
                  long_offset='Long · last', prior='Previous', quiet='Quiet', no_upcoming='No side control',
                  upcoming='Upcoming', recovery='Last − interior', suppression='Before last − baseline',
                  offset='Last', interior='Interior', engagement='Cue change', baseline='Pre-cue',
                  negative_time='Pre-cue change', first_lag='First lick', cue_lag='Go cue',
                  control_lag='Before cue', previous_early='Previous · early', previous_late='Previous · late',
                  previous_ramp='Previous · Δ', upcoming_ramp='Upcoming · Δ', unconditional='No side control',
                  stop_change='Stop − continue', pre_change='Earlier change', stop_before='Before stop',
                  stop_after='After stop', short_outcome='Short · reward', near_change='Cue change',
                  near_before='Before cue', near_after='After cue', near_negative='Earlier change',
                  strict_change='Strict history', coming_early='Upcoming · early', coming='Upcoming · late',
                  past='Previous · late', one_ahead='Next trial', earlier_change='Earlier change',
                  before='Before', after='After', rebound='Stop − continue', alternate='Other baseline',
                  isolated='Isolated miss', silent='Longer silence', prior_only='Prior response',
                  local='Local pair', latency='Latency pair', reward='Prior reward', previous_window='Earlier',
                  positive='At lick', prior_trend='Earlier change', trend='Stop − continue',
                  region_delta='ACB − CP', clock_0='At cue', clock_remote='Distant baseline',
                  clock_dip='Pre-cue dip', clock_absolute='Absolute rate', long_0='Longer silence',
                  partial='Rate adjusted', antecedent='Earlier change', trimmed='Lower 80%',
                  cp_partial='CP adjusted', paired_delta='ACB − CP', fast='Fast − miss',
                  slow='Slow − miss', fast_minus_slow='Fast − slow', response_only='Choices only',
                  earlier='Earlier change', same='Pre-cue change', same_pre='Pre-cue rate',
                  same_post='After cue', same_change='Cue change', base='Fast − slow',
                  strict='Matched history', first50='0–50 ms', second50='50–100 ms', base_lick='Before lick',
                  observed='Observed', predicted='Predicted', residual='Remaining',
                  sham='Earlier template', reversed_shape='Reversed', left_omission='Left · omitted',
                  left_reward='Left · rewarded', right_omission='Right · omitted',
                  right_reward='Right · rewarded', motor='Lick pattern', pretrend='Pre-cue change',
                  boundary='At cue · 25 ms', later_change='Later change', ipsi_omit='Ipsi · omission',
                  contra_omit='Contra · omission', omitted='Ipsi − contra · omit',
                  rewarded='Ipsi − contra · reward', clock='Cue − lick error', pre_clock='Pre-cue',
                  post_clock='Post-cue', swap_clock='Reversed folds', restricted='Same schedule',
                  adjusted='Adjusted', absolute_post='Post-cue rate', joint_pairs='Shared support')
    if selected.empty:
        return
    animals = sorted(table.mouse.unique())
    fig, ax = plt.subplots(figsize=(9, 3.7), layout='constrained')
    for i, (m, color) in enumerate(zip(animals, ['#684893', '#589875', '#ca7364', '#4281ac'])):
        series = selected[selected.mouse == m].set_index('test').effect.reindex(names)
        ax.scatter(np.arange(len(names)) + (i-(len(animals)-1)/2)*.085, series, s=40,
                   label=m, color=color, lw=0, alpha=.8, zorder=3)
    for i, n in enumerate(names):
        vals = selected[selected.test == n].effect
        if len(vals):
            ax.plot([i-.2, i+.2], [vals.mean()]*2, color='#223648', lw=2,
                    label='Mouse mean' if i == 0 else None)
    ax.set_xlim(-.5, len(names)-.5)
    ax.set_xticks(range(len(names)), [labels[n] for n in names])
    ax.set_ylabel({'signed_hz': 'Rate contrast (Hz)', 'product_hz2': 'Split product (Hz²)',
                   'signed_error_hz2': 'Squared error difference (Hz²)',
                   'lag_gain': 'Held-out correlation gain'}[metric])
    ax.set_title({'CP': 'Caudoputamen', 'ACB': 'Nucleus accumbens', 'all': 'CP and ACB',
                  'ACB_difference': 'Nucleus accumbens · suppressed minus activated',
                  'ACB_minus_CP': 'Nucleus accumbens minus caudoputamen'}[group],
                 loc='left', fontsize=11)
    ax.set_axisbelow(True)
    ax.yaxis.grid(color='#d6dfe5', lw=.6)
    ax.axhline(0, lw=.8, color='#46596a', zorder=1)
    ax.legend(ncol=5, frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.1))
    path = root/'mouse_effects.png'
    with path.open('xb') as f:
        fig.savefig(f, format='png', dpi=180)
    plt.close(fig)
    with Image.open(path) as img:
        img.verify()
    print('PNG verified, font', font, flush=True)


def run(args):
    require_compute()
    if not __debug__:
        raise RuntimeError('Enable validation checks')
    deadline = datetime.fromisoformat(args.deadline).astimezone(timezone.utc)
    left = int((deadline - datetime.now(timezone.utc)).total_seconds())
    if left < 90:
        raise RuntimeError('Too close to deadline')
    signal.alarm(min(left, 420))
    job = os.environ['EDEN_JOB_ID']
    root = Path(os.environ['EDEN_OUTPUT_DIR'])/'foraging'
    root.mkdir()
    os.environ.update(MPLCONFIGDIR=str(root/'mpl'), TMPDIR=str(root))
    disk_guard(root, args.reserve)
    cfg = dict(**vars(args), job=job, filters=OmegaConf.to_container(load_unit_filters()),
               python=sys.version, numpy=np.__version__, pandas=pd.__version__, inputs=str(ACTIVE_H5_ROOT))
    write_json(root/'settings.json', cfg)
    self_test()
    print('Synthetic checks passed', flush=True)
    if args.task in ('audit', 'eligibility', 'corroborate', 'report_figures', 'trial_clock',
                     'prospective', 'forecast_check'):
        if args.task == 'trial_clock':
            from .trial_clock import verify
        elif args.task == 'prospective':
            from .prospective import verify
        elif args.task == 'forecast_check':
            from .forecast_check import verify
        elif args.task == 'eligibility':
            from .eligibility import verify
        elif args.task == 'corroborate':
            from .corroborate import verify
        elif args.task == 'report_figures':
            from .report_figures import verify
        else:
            from .audit import verify
        verify(args, root, disk_guard)
        print('Allocated output bytes', disk_guard(root, args.reserve), flush=True)
        write_json(root.parent/'eden-result.json', dict(artifactId='foraging-'+job,
                                                       resolvedConfig='output/foraging/settings.json'))
        return
    module, group, metric, snapshot = TASKS[args.task]
    tests = Contrasts(args.seed, args.block, args.repeats)
    tests.balance = []
    tests.extra = {}
    if hasattr(module, 'setup'):
        module.setup(tests, args.jobs)
    metadata, units, trials = [], [], []
    files = sorted(ACTIVE_H5_ROOT.glob('*.h5'))
    if len(files) != 11:
        raise ValueError(f'Expected 11 HDF5 recordings, found {len(files)}')
    for path in files:
        disk_guard(root, args.reserve)
        print(path.name, flush=True)
        with Recording(path) as rec:
            s = Session(rec, args.gap)
            metadata.append(s.meta)
            print({k: v for k, v in s.meta.items() if isinstance(v, int)}, flush=True)
            tests.start(s)
            module.run(s, tests)
            units.append(s.units.assign(session=s.name, mouse=s.mouse))
            trials.append(s.t.assign(session=s.name, mouse=s.mouse))
    units, trials = pd.concat(units), pd.concat(trials)
    write_json(root/'sources.json', metadata)
    units.to_csv(root/'units.csv', mode='x', index=False)
    precision = '%.17g' if args.task == 'behavior' else '%.9g'
    trials.to_csv(root/'trials.csv', mode='x', index=False, float_format=precision)
    check_cohort(units, trials)
    write_json(root/'reference_sha256.json', check_reference(units, metadata))
    print('Cohort and source checks passed', flush=True)
    if args.task == 'behavior':
        behavior.describe(trials.reset_index(drop=True), root, args)
        print('Allocated output bytes', disk_guard(root, args.reserve), flush=True)
        write_json(root.parent/'eden-result.json', dict(artifactId='foraging-'+job,
                                                       resolvedConfig='output/foraging/settings.json'))
        return
    if not tests.units:
        pd.DataFrame(tests.audit).to_csv(root/'eligibility.csv', mode='x', index=False)
        raise ValueError('No supported contrast. Inspect trial audit.')
    if hasattr(module, 'finish'):
        module.finish(tests)
    tables = tests.summarize()
    for name, frames in tests.extra.items():
        tables[name] = pd.concat(frames)
    if 'lags' in tables:
        df = tables['lags'].merge(units[['global_unit_id', 'mouse']], on='global_unit_id',
                                  validate='many_to_one')
        means = df.groupby(['test', 'mouse', 'session']).lag_gain.mean()
        expected = means.groupby(['test', 'mouse']).mean()
        observed = tables['mice'].query("group == 'all' and metric == 'lag_gain'").set_index(['test', 'mouse'])
        np.testing.assert_allclose(expected, observed.effect.reindex(expected.index), atol=1e-10)
    if tests.balance:
        tables['support'] = (pd.DataFrame(tests.balance) if isinstance(tests.balance[0], dict)
                             else pd.concat(tests.balance))
    for name, table in tables.items():
        disk_guard(root, args.reserve)
        table.to_csv(root/f'{name}.csv', mode='x', index=False, float_format='%.9g')
    # Independent reconstruction of signed mouse effects from recorded unit coefficients.
    merged = tables['coefficients'].merge(units, on='global_unit_id', validate='many_to_one')
    if group != 'all':
        merged = merged[merged.region.eq(group)]
    means = merged[merged.scale.eq('Hz')].groupby(['test', 'mouse', 'session']).effect.agg(['size', 'mean'])
    expected = means[means['size'] >= 3].groupby(['test', 'mouse'])['mean'].mean()
    actual = tables['mice'].query("group == @group and metric == 'signed_hz'").set_index(['test', 'mouse'])
    assert set(expected.index) == set(actual.index)
    np.testing.assert_allclose(expected, actual.effect.reindex(expected.index), atol=1e-9)
    for key in ['summary', 'mice']:
        frame = tables[key]
        print(frame[(frame.group == group) & (frame.metric == metric) & frame.test.isin(snapshot)]
              .to_csv(index=False, float_format='%.6g'), flush=True)
    plot_group = {'pause': 'ACB_difference', 'regional': 'ACB_minus_CP',
                  'transfer': 'ACB_minus_CP', 'movement': 'ACB_minus_CP',
                  'alignment': 'ACB_minus_CP', 'context': 'ACB_minus_CP'}.get(args.task, group)
    plot_mice(tables['mice'], plot_group, metric, snapshot, root)
    print('Allocated output bytes', disk_guard(root, args.reserve), flush=True)
    write_json(root.parent/'eden-result.json', dict(artifactId='foraging-'+job,
                                                   resolvedConfig='output/foraging/settings.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=[*TASKS, 'audit', 'eligibility', 'corroborate', 'report_figures',
                                         'trial_clock', 'prospective', 'forecast_check'])
    parser.add_argument('--jobs', nargs='*')
    parser.add_argument('--deadline', required=True)
    parser.add_argument('--reserve', type=int, default=10*1024**3)
    parser.add_argument('--gap', type=float, choices=[.35, .5, .7], default=.5)
    parser.add_argument('--block', type=int, choices=[10, 20, 30, 40], default=20)
    parser.add_argument('--repeats', type=int, choices=[999, 1999, 4999], default=1999)
    parser.add_argument('--seed', type=int, default=20261221)
    run(parser.parse_args())
