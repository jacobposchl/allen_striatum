"""Inspect saved choice-window OLS validation and recording-quality associations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from src.data.io import resolve
from src.data.recording import Recording
from src.data.task import selected_units
from src.data.unit_filters import load_unit_filters
from src.experiments.tuning.choice_bout_rate_glm import chronological_folds


def fold_distribution(validation, audit, cfg):
    count_columns = [f'{subset}_condition_{condition}_trials'
                     for subset in ('train', 'test') for condition in range(4)]
    shared = ['train_trials', 'test_trials', *count_columns]
    groups = validation.groupby(['recording', 'fold'])
    if groups[shared].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Trial folds differ between neurons in a recording')
    saved = groups[shared].first()
    rows = []
    for recording in validation.recording.drop_duplicates():
        trials = audit.loc[audit.recording.eq(recording) & audit.status.eq('included')]
        trials = trials.sort_values('stored_trial_index')
        conditions = (2 * trials.choice_side + trials.rewarded).to_numpy(int)
        folds = chronological_folds(trials.block.to_numpy(int), int(cfg.validation.folds),
                                    int(cfg.validation.guard_blocks))
        for fold, train, test in folds:
            held_out = trials.loc[test]
            for subset, mask in [('test', test), ('train', train)]:
                counts = np.bincount(conditions[mask], minlength=4)
                expected = saved.loc[(recording, fold)]
                np.testing.assert_array_equal(counts, expected[
                    [f'{subset}_condition_{condition}_trials' for condition in range(4)]])
                assert mask.sum() == expected[f'{subset}_trials']
                for condition, count in enumerate(counts):
                    rows.append(dict(recording=recording, fold=fold + 1, subset=subset,
                                     choice='Left' if condition < 2 else 'Right',
                                     outcome='Reward' if condition % 2 else 'Omission',
                                     condition=condition, trials=int(count),
                                     fraction=float(count / mask.sum()), total_trials=int(mask.sum()),
                                     held_out_first_trial=int(held_out.stored_trial_index.min()) + 1,
                                     held_out_last_trial=int(held_out.stored_trial_index.max()) + 1,
                                     held_out_first_choice_s=float(held_out.choice_s.min()),
                                     held_out_last_choice_s=float(held_out.choice_s.max())))
    return pd.DataFrame(rows)


def draw_fold_distribution(distribution, threshold, path):
    order = distribution[['recording', 'fold']].drop_duplicates()
    row_index = pd.MultiIndex.from_frame(order)
    n_folds = int(distribution.fold.max())
    labels = []
    for recording, fold in order.itertuples(index=False, name=None):
        animal, date, *_ = recording.split('_')
        session = f'{animal} · {date}' if fold == (n_folds + 1) // 2 else ''
        labels.append(f'{session:>20}   F{fold}')
    norm = Normalize(0, 1)
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.bottom': False, 'axes.spines.left': False,
                         'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, .35 * len(order) + 1.1),
                                 sharey=True, layout='constrained')
        for ax, subset, title in zip(axes, ['test', 'train'], ['Held-out fold', 'Training trials']):
            part = distribution.loc[distribution.subset.eq(subset)]
            counts = part.pivot(index=['recording', 'fold'], columns='condition', values='trials')
            counts = counts.reindex(row_index).to_numpy(int)
            total = counts.sum(axis=1)
            fractions = counts / total[:, None]
            color = ax.imshow(fractions, cmap='Blues', norm=norm, aspect='auto')
            for row in range(len(order)):
                for column in range(4):
                    sparse = counts[row, column] < threshold
                    text_color = '#b42318' if sparse else ('white' if fractions[row, column] > .6 else '#222222')
                    ax.text(column, row, str(counts[row, column]), ha='center', va='center',
                            color=text_color, fontsize=9, weight='bold' if sparse else 'normal')
                    if sparse:
                        ax.add_patch(Rectangle((column - .48, row - .46), .96, .92,
                                               fill=False, edgecolor='#b42318', lw=.9))
                ax.text(4.15, row, str(total[row]), ha='center', va='center', color='.35', fontsize=9)
            for boundary in range(n_folds, len(order), n_folds):
                ax.axhline(boundary - .5, color='white', lw=4)
                ax.axhline(boundary - .5, color='.7', lw=.5)
            ax.set(xticks=[0, 1, 2, 3, 4.15],
                   xticklabels=['Left\nomission', 'Left\nreward', 'Right\nomission', 'Right\nreward', 'Total'],
                   yticks=np.arange(len(order)), xlim=(-.5, 4.55))
            ax.tick_params(axis='both', length=0)
            ax.xaxis.tick_top()
            ax.set_title(title, loc='left', pad=14, fontsize=12)
        axes[0].set_yticklabels(labels, fontfamily='monospace', fontsize=9)
        bar = fig.colorbar(color, ax=axes, fraction=.025, pad=.02, shrink=.42,
                           ticks=[0, .25, .5, .75, 1], format=PercentFormatter(1))
        bar.set_label('Fraction of trials in the row')
        fig.savefig(path, dpi=180)
        plt.close(fig)


def run(output):
    cfg = OmegaConf.load(output / 'config.yaml')
    validation = pd.read_csv(output / 'crossvalidation_folds.csv')
    audit = pd.read_csv(output / 'trial_audit.csv')
    distribution = fold_distribution(validation, audit, cfg)
    distribution.to_csv(output / 'session_fold_distribution.csv', index=False)
    draw_fold_distribution(distribution, cfg.validation.min_condition_trials_warning,
                           output / 'session_fold_distribution.png')
    print(f'Verified and plotted {distribution.recording.nunique()} sessions, '
          f'{distribution.fold.nunique()} folds each')
    units = pd.read_csv(output / 'unit_contrasts.csv')
    rows = []
    for term in ['side', 'outcome', 'interaction']:
        primary = units[f'{term}_beta']
        adjusted = units[f'time_adjusted_{term}_beta']
        change = (adjusted - primary).abs()
        rows.append(dict(term=term, median_absolute_change_hz=change.median(),
                         p95_absolute_change_hz=change.quantile(.95),
                         maximum_absolute_change_hz=change.max(),
                         primary_adjusted_correlation=primary.corr(adjusted)))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / 'time_sensitivity_summary.csv', index=False)
    print(summary.round(3).to_string(index=False))


def run_drift(cfg):
    source = resolve(cfg.source_results)
    source_cfg = OmegaConf.load(source / 'config.yaml')
    units = pd.read_csv(source / 'unit_contrasts.csv')
    support = pd.read_csv(source / 'session_support.csv').set_index('recording')
    cfg.unit_filters = load_unit_filters(cfg.get('unit_filters'))
    cfg.recording_root = source_cfg.recording_root
    metadata = []
    for recording_id in units.recording.unique():
        with Recording(resolve(cfg.recording_root) / f'{recording_id}.h5') as recording:
            if recording.identity != support.loc[recording_id, 'source_identity']:
                raise ValueError('Recording source differs from the fitted regression')
            _, current = selected_units(recording, regions=list(source_cfg.regions), unit_filters=cfg.unit_filters)
            current = current.loc[current.label.isin(source_cfg.labels)]
            expected = units.loc[units.recording.eq(recording_id), 'global_unit_id']
            if set(current.global_unit_id) != set(expected):
                raise ValueError('Current eligibility differs from the fitted neuron cohort')
            metadata.append(current[['global_unit_id', 'drift_ptp', 'presence_ratio', 'amplitude_cutoff']])
    units = units.merge(pd.concat(metadata, ignore_index=True), on='global_unit_id', validate='one_to_one')
    if not np.isfinite(units.drift_ptp).all():
        raise ValueError('Correlation requires finite drift values; report any exclusions explicitly')
    rows = []
    terms = [('side', 'Choice'), ('outcome', 'Outcome'), ('interaction', 'Interaction')]
    for term, _ in terms:
        change = f'{term}_absolute_change_hz'
        units[change] = (units[f'time_adjusted_{term}_beta'] - units[f'{term}_beta']).abs()
        rows.append(dict(term=term, scope='pooled', recording='', neurons=len(units),
                         correlation=spearmanr(units.drift_ptp, units[change]).statistic))
        # Compare relative neuron ranks within each session, removing session rank means.
        ranks = units.groupby('recording')[['drift_ptp', change]].rank(pct=True)
        ranks -= ranks.groupby(units.recording).transform('mean')
        rows.append(dict(term=term, scope='within_session_ranks', recording='', neurons=len(units),
                         correlation=ranks.drift_ptp.corr(ranks[change])))
        for recording_id, part in units.groupby('recording', sort=False):
            rho = (spearmanr(part.drift_ptp, part[change]).statistic
                   if part.drift_ptp.nunique() > 1 and part[change].nunique() > 1 else np.nan)
            rows.append(dict(term=term, scope='session', recording=recording_id,
                             neurons=len(part), correlation=rho))
    correlations = pd.DataFrame(rows)
    output = resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    fields = ['global_unit_id', 'recording', 'animal', 'region', 'label', 'pooled_rate_hz',
              'drift_ptp', 'presence_ratio', 'amplitude_cutoff']
    fields += [f'{term}_absolute_change_hz' for term, _ in terms]
    units[fields].to_csv(output / 'neuron_drift_sensitivity.csv', index=False)
    correlations.to_csv(output / 'correlations.csv', index=False)
    OmegaConf.save(cfg, output / 'config.yaml')
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout='constrained')
        for column, (term, label) in enumerate(terms):
            ax = axes[0, column]
            for group, color in [('Unlabeled', '#888888'), ('D1', '#d17b31'), ('D2', '#347eb8')]:
                part = units.loc[units.label.eq(group)]
                ax.scatter(part.drift_ptp, part[f'{term}_absolute_change_hz'], color=color,
                           s=13 if group == 'Unlabeled' else 22, alpha=.4 if group == 'Unlabeled' else .8,
                           linewidths=0, label='Untagged' if group == 'Unlabeled' else group)
            rho = correlations.loc[correlations.term.eq(term) & correlations.scope.eq('pooled'), 'correlation'].iloc[0]
            ax.set_title(f'{label} · pooled rho = {rho:.2f}', loc='left')
            ax.set_xscale('symlog', linthresh=1, linscale=.5)
            ax.set_yscale('symlog', linthresh=.01, linscale=.5)
            ax.set(xlabel='drift_ptp', ylabel='Absolute coefficient change (Hz)')
            ax.grid(alpha=.12)
            if column == 0:
                ax.legend(frameon=False, fontsize=8)
            ax = axes[1, column]
            part = correlations.loc[correlations.term.eq(term) & correlations.scope.eq('session')]
            y = np.arange(len(part))
            ax.scatter(part.correlation, y, color='#444444', s=23)
            ax.axvline(0, color='.65', lw=.8)
            ax.grid(axis='x', alpha=.12)
            labels = [f'{row.recording.split("_")[0]} · {row.recording.split("_")[1]}  (n={row.neurons})'
                      for row in part.itertuples()]
            ax.set(xlim=(-1.05, 1.05), ylim=(len(part) - .5, -.5), yticks=y,
                   yticklabels=labels if column == 0 else [''] * len(part),
                   xticks=[-1, -.5, 0, .5, 1], xlabel='Within-session Spearman rho')
            ax.tick_params(axis='y', length=0, labelsize=8)
        fig.savefig(output / 'drift_sensitivity.png', dpi=180)
        plt.close(fig)
    print(correlations.loc[correlations.scope.ne('session')].pivot(
        index='term', columns='scope', values='correlation').round(3).to_string())
    print(f'{len(units)} neurons across {units.recording.nunique()} sessions; no additional exclusions')
