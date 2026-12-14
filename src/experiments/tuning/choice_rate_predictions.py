"""Compare saved held-out predictions with observed firing rates in trial order."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.io import resolve
from src.experiments.tuning.choice_rate_plots import load_validated_results


def load_predictions(source, units):
    """Verify fold predictions and error scores before plotting their trial traces."""
    predictions = pd.read_csv(source / 'held_out_predictions.csv')
    folds = pd.read_csv(source / 'crossvalidation_folds.csv')
    if (predictions.duplicated(['global_unit_id', 'stored_trial_index']).any()
            or set(predictions.global_unit_id) != set(units.global_unit_id)):
        raise ValueError('Expected exactly one held-out prediction per included neuron-trial')
    fields = ['observed_rate_hz', 'predicted_rate_hz', 'baseline_rate_hz']
    if not np.isfinite(predictions[fields]).all().all():
        raise ValueError('Held-out firing rates must be finite')
    metadata = units[['global_unit_id', 'recording', 'hemisphere']]
    checked = predictions.merge(metadata, on=['global_unit_id', 'recording'],
                                how='left', validate='many_to_one')
    if checked.hemisphere.isna().any() or not checked.condition.isin(range(4)).all():
        raise ValueError('Prediction identities or trial conditions do not match the fitted units')
    audit = pd.read_csv(source / 'trial_audit.csv')
    audit = audit.loc[audit.status.eq('included'),
                      ['recording', 'stored_trial_index', 'choice_side', 'rewarded', 'block']]
    checked = checked.merge(audit, on=['recording', 'stored_trial_index', 'block'],
                            how='left', validate='many_to_one')
    np.testing.assert_array_equal(checked.condition, 2 * checked.choice_side + checked.rewarded)
    coefficients = [f'{term}_beta' for term in ['intercept', 'side', 'outcome', 'interaction']]
    checked = checked.merge(folds[['global_unit_id', 'fold', *coefficients, 'baseline_rate_hz']],
                            on=['global_unit_id', 'fold'], how='left', validate='many_to_one',
                            suffixes=('', '_fold'))
    side = (checked.condition.floordiv(2).eq(checked.hemisphere.eq('Right').astype(int))).astype(float) - .5
    outcome = checked.condition.mod(2) - .5
    expected = (checked.intercept_beta + side * checked.side_beta
                + outcome * checked.outcome_beta + side * outcome * checked.interaction_beta)
    np.testing.assert_allclose(checked.predicted_rate_hz, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(checked.baseline_rate_hz, checked.baseline_rate_hz_fold)
    errors = predictions.assign(
        model_error=(predictions.observed_rate_hz - predictions.predicted_rate_hz) ** 2,
        baseline_error=(predictions.observed_rate_hz - predictions.baseline_rate_hz) ** 2)
    scores = errors.groupby(['global_unit_id', 'fold']).agg(
        model_sse=('model_error', 'sum'), baseline_sse=('baseline_error', 'sum'),
        test_trials=('stored_trial_index', 'size'))
    saved = folds.set_index(['global_unit_id', 'fold'])
    if set(scores.index) != set(saved.index):
        raise ValueError('Held-out predictions do not cover every saved fold')
    for field in ['model_sse', 'baseline_sse', 'test_trials']:
        np.testing.assert_allclose(scores[field], saved[field].reindex(scores.index),
                                   rtol=1e-9, atol=1e-8)
    total = scores.groupby('global_unit_id').sum()
    indexed_units = units.set_index('global_unit_id').reindex(total.index)
    np.testing.assert_array_equal(total.test_trials, indexed_units.trials)
    np.testing.assert_allclose(1 - total.model_sse / total.baseline_sse,
                               indexed_units.cv_relative_mse_gain, rtol=1e-9, atol=1e-10)
    print(f'Checked {len(predictions):,} held-out predictions against fold coefficients and error scores.')
    return predictions


def select_examples(units, labels, selections):
    """Select fixed performance quantiles within each cell type, without inspecting traces."""
    eligible = units.loc[units.cv_complete & np.isfinite(units.cv_relative_mse_gain)]
    rows = []
    for label in labels:
        local = eligible.loc[eligible.label.eq(label)].sort_values('global_unit_id')
        if len(local) < len(selections):
            raise ValueError(f'Too few complete held-out evaluations for {label}')
        chosen = set()
        for selection in selections:
            quantile = float(selection.quantile)
            if not 0 <= quantile <= 1:
                raise ValueError('Performance quantiles must be between zero and one')
            target = local.cv_relative_mse_gain.quantile(quantile)
            available = local.loc[~local.global_unit_id.isin(chosen)]
            row = available.loc[(available.cv_relative_mse_gain - target).abs().idxmin()].copy()
            chosen.add(row.global_unit_id)
            row['example'] = selection.name
            row['selection_quantile'] = quantile
            rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def draw_predictions(examples, predictions, cfg, path):
    label = examples.label.iloc[0]
    label_text = 'Untagged' if label == 'Unlabeled' else label
    color = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#555555'}[label]
    observed_color, baseline_color = '#a6adb5', '#303943'
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False}):
        fig, axes = plt.subplots(len(examples), 2, figsize=(15, 3.05 * len(examples) + .9),
                                 gridspec_kw={'width_ratios': [2, 1]}, squeeze=False)
        fig.subplots_adjust(left=.055, right=.985, bottom=.065, top=.865,
                            hspace=.65, wspace=.12)
        for row_index, example in enumerate(examples.itertuples()):
            part = predictions.loc[predictions.global_unit_id.eq(example.global_unit_id)]
            part = part.sort_values('stored_trial_index').copy()
            part['trial_number'] = part.stored_trial_index + 1
            fold_ids = sorted(part.fold.unique())
            middle_fold = fold_ids[len(fold_ids) // 2]
            middle = part.loc[part.fold.eq(middle_fold)]
            count = min(int(cfg.zoom_trials), len(middle))
            first = (len(middle) - count) // 2
            zoom = middle.iloc[first:first + count]
            maximum = float(part[['observed_rate_hz', 'predicted_rate_hz', 'baseline_rate_hz']].max().max())
            minimum = min(0., float(part.predicted_rate_hz.min()))
            margin = max(.5, .13 * (maximum - minimum))
            for column, displayed in enumerate([part, zoom]):
                ax = axes[row_index, column]
                # Missing/excluded trials stay empty; each fold is drawn separately.
                for _, fold in displayed.groupby('fold', sort=True):
                    x = np.arange(fold.trial_number.min(), fold.trial_number.max() + 1)
                    trace = fold.set_index('trial_number').reindex(x)
                    ax.plot(x, trace.observed_rate_hz, color=observed_color, lw=.6,
                            marker='.', ms=3 if column else 2.5, alpha=.85, zorder=2)
                    ax.plot(x, trace.baseline_rate_hz, color=baseline_color, lw=.9,
                            ls='--', alpha=.8, zorder=3)
                    ax.plot(x, trace.predicted_rate_hz, color=color, lw=1.05,
                            marker='.', ms=3 if column else 2.5, zorder=4)
                ax.set(xlim=(displayed.trial_number.min() - .5, displayed.trial_number.max() + .5),
                       ylim=(minimum - .04 * margin, maximum + margin), xlabel='Trial number')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.grid(axis='y', color='#e9ecef', lw=.6)
                ax.set_axisbelow(True)
                ax.spines[['left', 'bottom']].set_color('#cbd0d6')
                ax.tick_params(labelsize=9, length=3, color='#8e969f')
                if column:
                    ax.tick_params(labelleft=False)
                else:
                    ax.set_ylabel('Firing rate (Hz)')
            full, detail = axes[row_index]
            for previous, following in zip(fold_ids[:-1], fold_ids[1:]):
                boundary = (part.loc[part.fold.eq(previous), 'trial_number'].max()
                            + part.loc[part.fold.eq(following), 'trial_number'].min()) / 2
                full.axvline(boundary, color='#929aa3', lw=.9, ls=':')
            for fold_id, fold in part.groupby('fold'):
                center = (fold.trial_number.min() + fold.trial_number.max()) / 2
                full.text(center, .98, f'Fold {fold_id + 1}', transform=full.get_xaxis_transform(),
                          ha='center', va='top', fontsize=8, color='#68727d')
            full.axvspan(zoom.trial_number.min() - .5, zoom.trial_number.max() + .5,
                         color='#d9e0e7', alpha=.3, zorder=0)
            gain = 100 * example.cv_relative_mse_gain
            title = f'{example.example} · {example.region} · unit {example.unit_id} · {gain:+.1f}% error reduction'
            full.set_title(f'{title}\n{example.animal} · {example.session[:10]}', loc='left', fontsize=10)
            detail.set_title(f'Detail · fold {middle_fold + 1}', loc='left', fontsize=10)
        fig.suptitle(f'{label_text} · actual and held-out predicted firing rate', fontsize=15, y=.985)
        handles = [Line2D([], [], color=observed_color, marker='.', lw=1, label='Actual'),
                   Line2D([], [], color=color, marker='.', lw=1.3, label='Held-out prediction'),
                   Line2D([], [], color=baseline_color, ls='--', lw=1, label='Training-mean baseline')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .955),
                   ncol=3, frameon=False, fontsize=10)
        fig.savefig(path, dpi=int(cfg.dpi))
        plt.close(fig)


def run(cfg):
    if int(cfg.zoom_trials) < 2 or int(cfg.dpi) <= 0:
        raise ValueError('Expected at least two zoom trials and a positive image resolution')
    source, output = resolve(cfg.source_results), resolve(cfg.output)
    units, fit_cfg, cfg.unit_filters = load_validated_results(source, cfg.get('unit_filters'))
    predictions = load_predictions(source, units)
    examples = select_examples(units, cfg.labels, cfg.selections)
    output.mkdir(parents=True, exist_ok=True)
    fields = ['example', 'selection_quantile', 'global_unit_id', 'recording', 'animal', 'session',
              'unit_id', 'region', 'label', 'trials', 'pooled_rate_hz', 'cv_relative_mse_gain',
              'cv_sparse_train', 'cv_sparse_test']
    examples[fields].to_csv(output / 'selected_examples.csv', index=False)
    cfg.recording_root = fit_cfg.recording_root
    for field in ['regions', 'model', 'window', 'window_s', 'uncertainty', 'validation']:
        cfg[field] = fit_cfg[field]
    OmegaConf.save(cfg, output / 'config.yaml')
    for label, local in examples.groupby('label', sort=False):
        name = 'untagged' if label == 'Unlabeled' else label.lower()
        path = output / f'{name}_predicted_actual.png'
        draw_predictions(local, predictions, cfg, path)
        print(f'Saved {path}')
    print(examples[['label', 'example', 'region', 'unit_id', 'cv_relative_mse_gain']]
          .round(4).to_string(index=False))
