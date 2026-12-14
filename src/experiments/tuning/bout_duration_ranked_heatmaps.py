"""Rank neurons by held-out temporal-profile prediction from three bout groups.

Within each outcome, compare nuisance-only predictions with two additional
categorical duration-group coefficients. Tertile boundaries are fitted using
training trials in each fold. Rank by the equally weighted mean of reward and
omission error reductions; require both outcomes to be evaluable. This is an
error-reduction score, not mutual information or a significance test.
Displayed means use all trials, including silent trials; each neuron's mean
and SD are shared across all 12 panel profiles for comparable colors.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from src.data.io import resolve
from src.experiments.tuning.choice_bout_duration import nuisance_design


def duration_group_cv(counts, trials, source_cfg, minimum_group_trials):
    totals = counts.sum(1)
    active = totals > 0
    trials = trials.loc[active].reset_index(drop=True)
    shape = counts[active]/totals[active, None]
    nuisance = nuisance_design(trials, totals[active])
    duration = trials.duration_s.to_numpy()
    onsets = trials.onset_s.to_numpy()
    blocks = trials.stored_trial_index.to_numpy() // int(source_cfg.dependence_block_trials)
    records = []
    for fold in range(int(source_cfg.folds)):
        test = np.flatnonzero(blocks % int(source_cfg.folds) == fold)
        if not len(test):
            return np.nan, records
        overlap = ((onsets[:, None]+source_cfg.window_s[1] > onsets[test][None, :]+source_cfg.window_s[0]) &
                   (onsets[:, None]+source_cfg.window_s[0] < onsets[test][None, :]+source_cfg.window_s[1]))
        train = np.flatnonzero(~overlap.any(axis=1))
        if len(train) < nuisance.shape[1]+5:
            return np.nan, records
        cuts = np.quantile(duration[train], [1/3, 2/3])
        groups = np.searchsorted(cuts, duration, side='left')
        group_counts = np.bincount(groups[train], minlength=3)
        if group_counts.min() < minimum_group_trials:
            return np.nan, records
        full = np.column_stack([nuisance, groups == 1, groups == 2])
        if np.linalg.matrix_rank(full[train])-np.linalg.matrix_rank(nuisance[train]) != 2:
            return np.nan, records
        base_prediction = nuisance[test] @ np.linalg.lstsq(nuisance[train], shape[train], rcond=None)[0]
        full_prediction = full[test] @ np.linalg.lstsq(full[train], shape[train], rcond=None)[0]
        records.append(dict(fold=fold, train_trials=len(train), test_trials=len(test),
                            lower_cutoff_s=cuts[0], upper_cutoff_s=cuts[1],
                            short_train_trials=group_counts[0], middle_train_trials=group_counts[1],
                            long_train_trials=group_counts[2],
                            baseline_sse=np.sum((shape[test]-base_prediction)**2),
                            full_sse=np.sum((shape[test]-full_prediction)**2)))
    baseline_sse = sum(r['baseline_sse'] for r in records)
    gain = 1-sum(r['full_sse'] for r in records)/baseline_sse if baseline_sse > 0 else np.nan
    return gain, records


def group_profiles(counts, trials, edges, minimum_trials):
    profiles = np.full((4, 3, counts.shape[1], counts.shape[2]), np.nan)
    support = []
    width = np.diff(edges)
    for outcome_index, outcome in enumerate(['reward', 'omission']):
        outcome_mask = trials.outcome.eq(outcome).to_numpy()
        cuts = np.quantile(trials.loc[outcome_mask, 'duration_s'], [1/3, 2/3])
        groups = np.searchsorted(cuts, trials.duration_s.to_numpy(), side='left')
        for side in range(2):
            condition = 2*outcome_index+side
            for group in range(3):
                selected = outcome_mask & trials.choice_side.eq(side).to_numpy() & (groups == group)
                supported = selected.sum() >= minimum_trials
                if supported:
                    profiles[condition, group] = counts[selected].mean(0)/width
                support.append(dict(condition_index=condition, outcome=outcome,
                                    side='left' if side == 0 else 'right', duration_group=group,
                                    trials=int(selected.sum()), plotted=bool(supported),
                                    median_duration_s=float(trials.loc[selected, 'duration_s'].median()),
                                    lower_cutoff_s=cuts[0], upper_cutoff_s=cuts[1]))
    return profiles, pd.DataFrame(support)


def shared_zscore(profiles):
    mean = np.nanmean(profiles, axis=(0, 1, 3), keepdims=True)
    sd = np.nanstd(profiles, axis=(0, 1, 3), keepdims=True)
    return np.divide(profiles-mean, sd, out=np.full_like(profiles, np.nan), where=sd > 1e-12)


def draw(session, ranked, z, support, edges, cfg, path):
    n = len(ranked)
    fig, axes = plt.subplots(4, 3, figsize=(14, 13), sharex=True, sharey=True, layout='constrained')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e4e4e4')
    for row, label in enumerate(['Left · reward', 'Right · reward', 'Left · omission', 'Right · omission']):
        for col, group in enumerate(['Short', 'Middle', 'Long']):
            ax = axes[row, col]
            meta = support.loc[(support.condition_index == row) & (support.duration_group == col)].iloc[0]
            im = ax.imshow(z[row, col], origin='upper', aspect='auto', interpolation='nearest',
                           extent=[edges[0], edges[-1], n+.5, .5], cmap=cmap,
                           vmin=-float(cfg.zscore_limit), vmax=float(cfg.zscore_limit))
            ax.axvline(0, color='#111111', lw=1, ls='--')
            if np.isfinite(meta.median_duration_s):
                ax.axvline(meta.median_duration_s, color='#444444', lw=1, ls=':')
            duration_label = f' · median {meta.median_duration_s:.2f} s' if np.isfinite(meta.median_duration_s) else ''
            ax.set_title(f'{group} · n={meta.trials}'+duration_label, fontsize=10)
            if not meta.plotted:
                ax.text(.5, .5, 'Insufficient trials', ha='center', va='center', transform=ax.transAxes, color='#555555')
            if col == 0:
                ax.set_ylabel(label+'\nNeuron rank', fontsize=11)
            if row == 3:
                ax.set_xlabel('Time from bout onset (s)')
            ax.set_yticks(np.unique([1, max(1, round(n/2)), n]))
    fig.suptitle(f'{session} · {n} neurons ranked by held-out duration-group gain', fontsize=15)
    fig.colorbar(im, ax=axes, shrink=.65, pad=.02, extend='both',
                 label='Firing rate z-score (shared across panels per neuron)')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(cfg):
    source, output = resolve(cfg.source), resolve(cfg.output)
    source_cfg = OmegaConf.load(source/'config.yaml')
    inventory = pd.read_csv(source/'recordings.csv')
    trials = pd.read_csv(source/'trial_bouts.csv')
    units = pd.read_csv(source/'units.csv')
    old_metrics = pd.read_csv(source/'neuron_shape_associations.csv')
    output.mkdir(parents=True, exist_ok=True)
    (output/'cache').mkdir(exist_ok=True)
    OmegaConf.save(cfg, output/'config.yaml')
    rankings, fold_rows, support_rows, manifest = [], [], [], []
    with threadpool_limits(limits=int(cfg.cpu_threads)):
        for rec in inventory.itertuples():
            with np.load(source/'cache'/rec.cache) as cache:
                counts, edges = cache['counts'].astype(float), cache['edges_s']
                ids = cache['unit_id']
                part = trials.loc[trials.session.eq(rec.session)].set_index('stored_trial_index').loc[cache['stored_trial_index']].reset_index()
            metadata = units.loc[units.session.eq(rec.session)].set_index('id').loc[ids]
            scores = old_metrics.loc[old_metrics.session.eq(rec.session)].pivot(index='unit_id', columns='outcome', values='cv_incremental_r2')
            eligible = scores.index[scores[['reward', 'omission']].notna().all(axis=1)]
            rows = []
            for unit_index, uid in enumerate(ids):
                row = dict(session=rec.session, unit_id=uid, unit_index=unit_index,
                           region=metadata.loc[uid, 'ccf_acronym'], status='insufficient_support_in_both_outcomes')
                if uid in eligible:
                    for outcome in ['reward', 'omission']:
                        mask = part.outcome.eq(outcome).to_numpy()
                        gain, folds = duration_group_cv(counts[mask, unit_index], part.loc[mask].reset_index(drop=True),
                                                        source_cfg, int(cfg.minimum_training_group_trials))
                        row[outcome+'_cv_gain'] = gain
                        fold_rows.extend(dict(session=rec.session, unit_id=uid, outcome=outcome, **f) for f in folds)
                    if np.isfinite([row['reward_cv_gain'], row['omission_cv_gain']]).all():
                        row.update(status='ranked', cv_gain=(row['reward_cv_gain']+row['omission_cv_gain'])/2)
                    else:
                        row['status'] = 'insufficient_training_group_support'
                rows.append(row)
            table = pd.DataFrame(rows).sort_values(['cv_gain', 'unit_id'], ascending=[False, True], na_position='last')
            ranked = table.loc[table.status.eq('ranked')].copy()
            if ranked.empty:
                raise ValueError(f'No neurons can be ranked in {rec.session}')
            ranked['rank'] = np.arange(1, len(ranked)+1)
            table = table.merge(ranked[['unit_id', 'rank']], on='unit_id', how='left', validate='one_to_one')
            profiles, support = group_profiles(counts[:, ranked.unit_index.to_numpy()], part, edges, int(cfg.minimum_panel_trials))
            z = shared_zscore(profiles)
            support['session'] = rec.session
            stem = rec.session.replace(' · ', '_')
            np.savez_compressed(output/'cache'/(stem+'.npz'), mean_rate_hz=profiles, row_zscore=z,
                                unit_id=ranked.unit_id.to_numpy(), cv_gain=ranked.cv_gain.to_numpy(), edges_s=edges)
            path = output/(stem+'.png')
            draw(rec.session, ranked, z, support, edges, cfg, path)
            rankings.append(table)
            support_rows.append(support)
            manifest.append(dict(session=rec.session, ranked_neurons=len(ranked),
                                 positive_gain_neurons=int(ranked.cv_gain.gt(0).sum()),
                                 top_unit_id=ranked.unit_id.iloc[0], top_cv_gain=ranked.cv_gain.iloc[0], figure=str(path)))
            print(f'{rec.session}: {len(ranked)} ranked neurons; {ranked.cv_gain.gt(0).sum()} with positive held-out gain', flush=True)
    pd.concat(rankings, ignore_index=True).to_csv(output/'neuron_rankings.csv', index=False)
    pd.DataFrame(fold_rows).to_csv(output/'heldout_group_folds.csv', index=False)
    pd.concat(support_rows, ignore_index=True).to_csv(output/'panel_trial_counts.csv', index=False)
    pd.DataFrame(manifest).to_csv(output/'session_figures.csv', index=False)
    print(f'Saved {output}', flush=True)
