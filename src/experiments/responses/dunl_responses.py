"""Shared-kernel DUNL experiment with matched, guarded prediction evaluation."""
from copy import deepcopy
from itertools import product
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.ndimage import gaussian_filter1d

from src.data.io import require_compute, resolve
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.shared_temporal_data import collect_trials
from src.experiments.responses.shared_temporal_factors import fit_basis, time_masks
from src.models.dunl_response import load_reference, make_model, predict


def pack_trials(sessions, allowed, device, limit=None, seed=0):
    counts, units, phases, trials = [], [], [], []
    rng = np.random.default_rng(seed)
    for session in sessions:
        keep = np.flatnonzero(np.isin(session['split'], allowed))
        for local, index in enumerate(session['indices']):
            selected = np.sort(rng.choice(keep, min(limit, len(keep)), replace=False)) if limit else keep
            counts.append(session['counts'][local, selected])
            units.extend([index]*len(selected))
            phases.extend(selected)
            trials.extend(session['trials'].iloc[selected].source_trial_row.to_numpy())
    units = np.asarray(units)
    return dict(counts=torch.as_tensor(np.concatenate(counts)[:, None], dtype=torch.float32, device=device),
                unit=units, phase=np.asarray(phases), trial=np.asarray(trials),
                rows=[np.flatnonzero(units == i) for i in range(units.max()+1)])


def score(model, data, scales, masks, cfg, full=False, background_only=False):
    sums = np.zeros((len(data['rows']), 7))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(data['unit']), cfg.batch_size):
            end = min(start+cfg.batch_size, len(data['unit']))
            y = data['counts'][start:end]
            phase = data['phase'][start:end] % len(masks)
            obs = np.stack([masks[i][0] for i in phase]) if not full else np.ones((len(y), y.shape[-1]), bool)
            target = np.stack([masks[i][1] for i in phase]) if not full else obs
            observed = torch.as_tensor(obs[:, None], device=y.device, dtype=y.dtype)
            background = data['background'][data['unit'][start:end]] if 'background' in data else None
            log_rate, _ = predict(model, y, observed, background, background_only=background_only)
            p = log_rate.exp().cpu().numpy()[:, 0]
            raw = y.cpu().numpy()[:, 0]
            unit = data['unit'][start:end]
            normalizer = scales[unit]**2
            mse = (((raw-p)**2)*target).sum(axis=1)/normalizer
            constant = np.maximum((raw*obs).sum(axis=1)/obs.sum(axis=1), 1e-4)
            nll = ((p-raw*np.log(p))*target).sum(axis=1)
            null_nll = ((constant[:, None]-raw*np.log(constant[:, None]))*target).sum(axis=1)
            smooth = gaussian_filter1d(raw, 2., axis=1)
            smooth_mse = (((smooth-p)**2)*target).sum(axis=1)/normalizer
            smooth_energy = (((smooth-smooth.mean(axis=1, keepdims=True))**2)*target).sum(axis=1)/normalizer
            clipped = (((log_rate.cpu().numpy()[:, 0] >= 5-1e-6) |
                        (log_rate.cpu().numpy()[:, 0] <= -12+1e-6))*target).sum(axis=1)
            values = [mse, nll, null_nll, smooth_mse, smooth_energy, clipped, target.sum(axis=1)]
            for j, value in enumerate(values):
                sums[:, j] += np.bincount(unit, weights=value, minlength=len(sums))
    values = sums[:, :6]/sums[:, -1:]
    result = pd.DataFrame(values, columns=['mse', 'poisson_nll', 'constant_poisson_nll',
                                          'smoothed_mse', 'smoothed_energy', 'clipped_fraction'])
    result['unit_index'] = np.arange(len(result))
    return result


def train(reference, spec, data, validation, scales, masks, cfg, epochs, select=True):
    torch.manual_seed(int(cfg.seed))
    rng = np.random.default_rng(int(cfg.seed))
    model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], cfg, data['counts'].device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    best, best_epoch, best_state = np.inf, 0, None
    history = []
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        model.train()
        rows = np.concatenate([rng.choice(r, min(len(r), cfg.trials_per_unit_per_epoch), replace=False)
                               for r in data['rows']])
        rng.shuffle(rows)
        losses = []
        for start in range(0, len(rows), cfg.batch_size):
            selected_rows = rows[start:start+cfg.batch_size]
            y = data['counts'][selected_rows]
            observed = torch.ones_like(y)
            target = observed
            if cfg.get('training_mode') == 'masked_prediction':
                phase = rng.integers(len(masks), size=len(y))
                observed = torch.as_tensor(np.stack([masks[i][0] for i in phase])[:, None], dtype=y.dtype, device=y.device)
                target = torch.as_tensor(np.stack([masks[i][1] for i in phase])[:, None], dtype=y.dtype, device=y.device)
            background = data['background'][data['unit'][selected_rows]] if 'background' in data else None
            log_rate, _ = predict(model, y, observed, background)
            loss = ((log_rate.exp()-y*log_rate)*target).sum()/target.sum()
            loss += cfg.kernel_smoothness*(model.H[..., 1:]-model.H[..., :-1]).square().sum()/len(model.H)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite DUNL training loss for {spec}, epoch {epoch}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            model.normalize_kernel()
            losses.append(float(loss.detach()))
        validation_mse = float(score(model, validation, scales, masks, cfg).mse.mean()) if select else np.nan
        history.append(dict(**spec, epoch=epoch, training_nll=np.mean(losses), validation_mse=validation_mse))
        if select and validation_mse < best-1e-5:
            best, best_epoch = validation_mse, epoch
            best_state = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or (select and epoch-best_epoch >= cfg.patience):
            print(f"K={spec['kernels']} L={spec['length']} lambda={spec['sparsity']:g} epoch={epoch} "
                  f"train={np.mean(losses):.5f} validation={validation_mse:.5f} "
                  f"seconds={time.monotonic()-started:.1f}", flush=True)
        if select and epoch-best_epoch >= cfg.patience:
            break
    if select:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    return model, history, best_epoch


def draw(model, data, units, masks, cfg, source_cfg, output, comparison, test, full):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    kernels = model.H.detach().cpu().numpy()[:, 0]
    columns = min(4, len(kernels))
    rows = int(np.ceil(len(kernels)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.6*columns, 2.35*rows),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for i, ax in enumerate(axes.flat):
        if i >= len(kernels):
            ax.set_visible(False)
            continue
        ax.plot(np.arange(kernels.shape[1])*source_cfg.bin_size_s, kernels[i],
                color='#557c67', lw=1.8)
        ax.axhline(0, lw=.7, color='#aeb5ba', zorder=0)
        ax.set_title(f'Kernel {i+1}', loc='left', fontsize=11, pad=8)
        ax.set_xticks(np.arange(0, kernels.shape[1]*source_cfg.bin_size_s, .5))
        ax.set_yticks([-.5, 0, .5])
        ax.margins(x=.02, y=.12)
        ax.grid(axis='y', color='#eceef0', lw=.7)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#c9cdd2')
        ax.tick_params(length=0, pad=5, colors='#42464c')
    fig.supxlabel('Lag (s)', fontsize=11)
    fig.supylabel('Log-count kernel (unit norm)', fontsize=11)
    fig.savefig(output/'learned_kernels.png', dpi=220, facecolor='white')
    plt.close(fig)
    # Fixed unit and trial choices from the preceding comparison, not selected by fit.
    original_units = pd.read_csv(resolve(cfg.source)/'units.csv')
    first_recording = original_units.recording_file.iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), sharex=True, layout='constrained')
    times = np.arange(data['counts'].shape[-1])*source_cfg.bin_size_s+source_cfg.window_s[0]+source_cfg.bin_size_s/2
    example_records = []
    for col, label in enumerate(['D1', 'D2', 'Unlabeled']):
        eligible = original_units[(original_units.recording_file == first_recording) & (original_units.label == label)]
        index = int(eligible.iloc[len(eligible)//2].unit_index)
        rows = data['rows'][index]
        rows = rows[data['phase'][rows] % len(masks) == 0]
        row = rows[len(rows)//3]
        y = data['counts'][row:row+1]
        observed, target = masks[0]
        raw = y.cpu().numpy()[0, 0]/source_cfg.bin_size_s
        for r in range(2):
            obs = observed if r == 0 else np.ones_like(observed)
            with torch.no_grad():
                background = data['background'][index:index+1] if 'background' in data else None
                log_rate, code = predict(model, y, torch.as_tensor(obs[None, None], device=y.device, dtype=y.dtype), background)
            prediction = log_rate.exp().cpu().numpy()[0, 0]/source_cfg.bin_size_s
            ax = axes[r, col]
            ax.plot(times, gaussian_filter1d(raw, 2.), color='.65', lw=1.2, label='Spikes smoothed 100 ms')
            ax.plot(times, prediction, color='#347a57', lw=1.5, label='DUNL')
            if background is not None:
                with torch.no_grad():
                    base, _ = predict(model, y, torch.as_tensor(obs[None, None], device=y.device, dtype=y.dtype),
                                      background, background_only=True)
                ax.plot(times, base.exp().cpu().numpy()[0, 0]/source_cfg.bin_size_s,
                        color='#a77b45', ls='--', lw=1., label='Mean-response background')
            if r == 0:
                ax.fill_between(times, 0, 1, where=~observed, step='mid', transform=ax.get_xaxis_transform(), color='.5', alpha=.1)
                ax.fill_between(times, 0, 1, where=target, step='mid', transform=ax.get_xaxis_transform(), color='#347a57', alpha=.13)
            else:
                ax.set_xlabel('Time from go cue (s)')
            ax.axvline(0, color='.3', ls=':', lw=.7)
            ax.grid(alpha=.15)
            if col == 0:
                ax.set_ylabel(('Missing-bin prediction' if r == 0 else 'All-bin reconstruction')+'\nRate (Hz)')
            example_records.extend(dict(unit_index=index, source_trial_row=int(data['trial'][row]),
                mode='masked' if r == 0 else 'full', time_s=t, prediction_hz=p, raw_hz=v)
                for t, p, v in zip(times, prediction, raw))
        color = {'D1': '#d17b31', 'D2': '#347eb8', 'Unlabeled': '#777777'}[label]
        axes[0, col].set_title(f"{label} · unit {int(eligible.iloc[len(eligible)//2].id)} · trial {data['trial'][row]}", color=color)
    axes[0, -1].legend(fontsize=8, frameon=False)
    fig.savefig(output/'trial_predictions.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(example_records).to_csv(output/'example_predictions.csv', index=False)
    baseline = comparison.groupby('method').mse.mean()
    scores = [baseline.unit_psth, baseline.factors, baseline.psth_residual_smoothing, test.mse.mean()]
    names = ['Unit PSTH + offset', '6 temporal factors', 'PSTH + local residual', 'DUNL']
    colors = ['.65', '#8e5b9f', '#477f99', '#347a57']
    if cfg.get('reconstruction_run'):
        standard = pd.read_csv(resolve(cfg.reconstruction_run)/'test_unit_scores.csv')
        background_scores = pd.read_csv(output/'background_unit_scores.csv')
        scores = scores[:3]+[standard.mse.mean(), background_scores.mse.mean(), test.mse.mean()]
        names = names[:3]+['DUNL: reconstruction training', 'Matched Poisson background', 'DUNL + background: masked training']
        colors = colors[:3]+['#9c796c', '#a77b45', '#347a57']
    gain = 100*(1-np.asarray(scores)/baseline.unit_psth)
    pd.DataFrame(dict(method=names, test_mse=scores, gain_over_psth_pct=gain)).to_csv(output/'comparison_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 3.7), layout='constrained')
    bars = ax.barh(names, gain, color=colors)
    ax.bar_label(bars, fmt='%.2f%%', padding=4)
    ax.invert_yaxis()
    ax.axvline(0, color='.4', lw=.7)
    ax.set(xlabel='Held-out error reduction vs unit PSTH (%)', title='Matched prediction comparison',
           xlim=(min(gain.min(), 0)-1.5, max(gain.max(), 0)+1.5))
    ax.grid(axis='x', alpha=.15)
    fig.savefig(output/'prediction_comparison.png', dpi=180)
    plt.close(fig)


def run(cfg):
    require_compute()
    torch.set_num_threads(2)
    source, output = resolve(cfg.source), resolve(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    source_cfg = OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(source_cfg.unit_filters) != load_unit_filters():
        raise ValueError('The original cohort does not match current shared filters')
    reference = load_reference(resolve(cfg.reference_root)/'model.py', cfg.reference_sha256)
    sessions, units, support, edges = collect_trials(source_cfg)
    pd.testing.assert_frame_equal(support, pd.read_csv(source/'session_support.csv'), check_dtype=False)
    saved = np.load(source/'model.npz')
    np.testing.assert_array_equal(units.global_unit_id.astype(str), saved['global_unit_id'])
    masks = time_masks(len(edges)-1, source_cfg)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    initial_scales = fit_basis(sessions, source_cfg)['scales']*source_cfg.bin_size_s
    training = pack_trials(sessions, ['train'], device)
    validation = pack_trials(sessions, ['validation'], device, limit=cfg.validation_trials_per_unit, seed=cfg.seed)
    def set_background(data, allowed):
        if cfg.get('background') == 'unit_psth':
            means = np.concatenate([s['counts'][:, np.isin(s['split'], allowed)].mean(axis=1) for s in sessions])
            data['background'] = torch.as_tensor(gaussian_filter1d(means, 2., axis=-1)[:, None], dtype=torch.float32, device=device)
    set_background(training, ['train'])
    set_background(validation, ['train'])
    print(f'DUNL on {device}: {len(units)} units; {len(training["unit"])} training neuron-trials.', flush=True)
    candidates, histories = [], []
    for kernels, duration, sparsity in product(cfg.kernel_counts, cfg.kernel_duration_s, cfg.sparsity):
        spec = dict(kernels=int(kernels), length=round(duration/source_cfg.bin_size_s), sparsity=float(sparsity))
        model, history, epoch = train(reference, spec, training, validation, initial_scales, masks, cfg, cfg.epochs)
        histories.extend(history)
        candidates.append(dict(spec=spec, epoch=epoch, state=deepcopy(model.state_dict()),
                               subset_mse=min(x['validation_mse'] for x in history)))
        pd.DataFrame(histories).to_csv(output/'training.csv', index=False)
    del training, validation
    validation = pack_trials(sessions, ['validation'], device)
    set_background(validation, ['train'])
    results = []
    for candidate in candidates:
        spec = candidate['spec']
        model = make_model(reference, spec['kernels'], spec['length'], spec['sparsity'], cfg, device)
        model.load_state_dict(candidate['state'])
        candidate['validation_mse'] = float(score(model, validation, initial_scales, masks, cfg).mse.mean())
        results.append(dict(**spec, selected_epoch=candidate['epoch'], validation_mse=candidate['validation_mse']))
    selected = min(candidates, key=lambda c: c['validation_mse'])
    print(f'Selected on full validation: {selected["spec"]}, epoch {selected["epoch"]}, MSE {selected["validation_mse"]:.6f}', flush=True)
    pd.DataFrame(results).to_csv(output/'validation.csv', index=False)
    del validation, candidates
    combined = pack_trials(sessions, ['train', 'validation'], device)
    set_background(combined, ['train', 'validation'])
    model, final_history, _ = train(reference, selected['spec'], combined, None, None, masks, cfg, selected['epoch'], select=False)
    pd.DataFrame(final_history).to_csv(output/'refit_training.csv', index=False)
    del combined
    test_data = pack_trials(sessions, ['test'], device)
    set_background(test_data, ['train', 'validation'])
    scales = saved['scales']*source_cfg.bin_size_s
    test = score(model, test_data, scales, masks, cfg)
    full = score(model, test_data, scales, masks, cfg, full=True)
    background_score = score(model, test_data, scales, masks, cfg, background_only=True)
    comparison = pd.read_csv(resolve(cfg.comparison)/'test_unit_scores.csv')
    for name, frame in [('test_unit_scores', test), ('reconstruction_unit_scores', full), ('background_unit_scores', background_score)]:
        frame.merge(units[['unit_index', 'global_unit_id', 'label', 'animal']], on='unit_index',
                    validate='one_to_one').to_csv(output/f'{name}.csv', index=False)
    baseline = comparison.pivot(index='unit_index', columns='method', values='mse')
    by_type = []
    for label, group in test.merge(units[['unit_index', 'label']], on='unit_index').groupby('label'):
        reference_scores = baseline.loc[group.unit_index]
        by_type.append(dict(label=label, units=len(group), dunl_mse=group.mse.mean(),
            factor_mse=reference_scores.factors.mean(), smoothing_mse=reference_scores.psth_residual_smoothing.mean(),
            gain_over_smoothing_pct=100*(1-group.mse.mean()/reference_scores.psth_residual_smoothing.mean())))
    pd.DataFrame(by_type).to_csv(output/'cell_type_summary.csv', index=False)
    summary = dict(units=len(units), test_neuron_trials=len(test_data['unit']), selected=selected['spec'],
        selected_epochs=selected['epoch'], test_mse=float(test.mse.mean()),
        gain_over_psth_pct=float(100*(1-test.mse.mean()/baseline.unit_psth.mean())),
        gain_over_factors_pct=float(100*(1-test.mse.mean()/baseline.factors.mean())),
        gain_over_local_residual_pct=float(100*(1-test.mse.mean()/baseline.psth_residual_smoothing.mean())),
        units_beating_local_residual_pct=float(100*np.mean(test.mse.to_numpy() < baseline.psth_residual_smoothing.to_numpy())),
        background_only_mse=float(background_score.mse.mean()),
        gain_over_matched_background_pct=float(100*(1-test.mse.mean()/background_score.mse.mean())),
        full_smoothed_variance_explained_pct=float(100*(1-full.smoothed_mse.mean()/full.smoothed_energy.mean())),
        clipped_test_fraction=float(test.clipped_fraction.mean()),
        poisson_nll_gain_vs_trial_constant=float((test.constant_poisson_nll-test.poisson_nll).mean()),
        poisson_nll_gain_vs_matched_background=float((background_score.poisson_nll-test.poisson_nll).mean()))
    cfg['resolved'] = dict(source_config=OmegaConf.to_container(source_cfg), summary=summary,
        algorithm='reference_DUNL_shared_dictionary_Poisson_FISTA_nonnegative_codes_signed_kernels',
        adaptations=['masked_likelihood_in_inference', 'unobserved_padding_at_window_edges',
                     'rate_adaptive_inference_step', 'log_expected_count_clamp_minus12_to5'],
        event_support='unconstrained_onsets_no_behavioral_covariates',
        training=f'{cfg.training_mode}_Poisson_loss_equal_unit_sampling',
        selection='guarded_missing_bin_validation_MSE_checkpoint_subset_then_full_validation_candidate_selection',
        full_bin_scores='descriptive_reconstruction_not_prediction')
    OmegaConf.save(cfg, output/'config.yaml')
    torch.save(dict(state_dict=model.state_dict(), spec=selected['spec'],
                    background=test_data.get('background')), output/'model.pt')
    pd.DataFrame(model.H.detach().cpu().numpy()[:, 0].T,
                 index=pd.Index(np.arange(model.kernel_length)*source_cfg.bin_size_s, name='lag_s'),
                 columns=[f'kernel_{i+1}' for i in range(model.kernel_num)]).to_csv(output/'kernels.csv')
    draw(model, test_data, units, masks, cfg, source_cfg, output, comparison, test, full)
    print(pd.Series(summary).to_string(), flush=True)
