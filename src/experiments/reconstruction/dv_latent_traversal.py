"""Forward anatomical trends in outcome latents and their exact decoded changes."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from src.data.io import require_compute
from src.experiments.reconstruction.outcome_anatomy import load_representations


def fit_directions(dv_mm, region, latents, observed):
    """Fit d ~ DV and d ~ region + DV, returning slopes per millimeter."""
    outputs = []
    targets = np.column_stack([latents, observed])
    for adjusted in [False, True]:
        columns = [np.ones(len(dv_mm))]
        if adjusted:
            columns.append(region)
        columns.append(dv_mm - dv_mm.mean())
        design = np.column_stack(columns)
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError('Insufficient anatomical variation to estimate a DV slope')
        outputs.append(np.linalg.lstsq(design, targets, rcond=None)[0][-1])
    return np.asarray(outputs)


def run(cfg):
    require_compute()
    source, output = Path(cfg.source), Path(cfg.output)
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    if cfg.step_um <= 0 or cfg.bootstrap_samples < 100:
        raise ValueError('Require a positive step and at least 100 bootstrap resamples')
    torch.set_num_threads(cfg.cpu_threads)
    units, models, observed, _, _, time, _ = load_representations(source)
    checkpoint = torch.load(source / 'checkpoint_best.pt', map_location='cpu', weights_only=False)
    weight = checkpoint['model']['decoder.4.weight'].numpy().astype(float)
    latents = models['Outcome difference']
    decoded = models['Decoded response difference']
    dimensions = latents.shape[1]
    dv_mm = units.ccf_dv.to_numpy(float) / 1000
    region = units.ccf_acronym.eq('ACB').to_numpy(float)
    if not np.isfinite(dv_mm).all() or set(units.ccf_acronym) != {'CP', 'ACB'}:
        raise ValueError('Require finite DV and both CP and ACB labels')
    sites = pd.MultiIndex.from_frame(units[['ccf_dv', 'ccf_ap', 'ccf_ml']]).factorize()[0]
    site_rows = {site: np.flatnonzero(sites == site) for site in np.unique(sites)}
    for rows in site_rows.values():
        if len(np.unique(region[rows])) != 1:
            raise ValueError('A CCF site has conflicting region labels')
    region_sites = [np.unique(sites[region == label]) for label in [0, 1]]
    step_mm = cfg.step_um / 1000
    slopes = fit_directions(dv_mm, region, latents, observed)
    latent_steps = slopes[:, :dimensions] * step_mm
    adjustments = latent_steps @ weight.T
    observed_adjustments = slopes[:, dimensions:] * step_mm
    # Fitting the decoded curves directly must agree with decoding the latent slopes.
    direct = fit_directions(dv_mm, region, decoded, observed)[:, :len(time)] * step_mm
    np.testing.assert_allclose(adjustments, direct, atol=1e-12)
    np.testing.assert_allclose((latents.mean(0) + latent_steps) @ weight.T - decoded.mean(0), adjustments, atol=1e-12)

    rng = np.random.default_rng(cfg.seed)
    boot = np.empty((cfg.bootstrap_samples, 2, 2, len(time)))
    for sample in range(cfg.bootstrap_samples):
        selected_sites = np.concatenate([rng.choice(group, len(group), replace=True) for group in region_sites])
        rows = np.concatenate([site_rows[site] for site in selected_sites])
        coefficients = fit_directions(dv_mm[rows], region[rows], latents[rows], observed[rows])
        boot[sample, :, 0] = coefficients[:, :dimensions] @ weight.T * step_mm
        boot[sample, :, 1] = coefficients[:, dimensions:] * step_mm
    bounds = np.quantile(boot, [.025, .975], axis=0)
    output.mkdir(parents=True)
    OmegaConf.save(cfg, output / 'config.yaml')
    names = ['Overall DV trend', 'DV trend adjusted for CP/ACB']
    rows, window_rows = [], []
    for index, name in enumerate(names):
        for response, values in enumerate([adjustments, observed_adjustments]):
            rows.append(pd.DataFrame(dict(analysis=name, response=['reconstructed', 'observed'][response],
                time_s=time, adjustment=values[index], lower_95=bounds[0, index, response], upper_95=bounds[1, index, response])))
            for window, (start, stop) in cfg.summary_windows.items():
                selected = (time >= start) & (time < stop)
                if not selected.any():
                    raise ValueError(f'Empty time window: {window}')
                estimates = boot[:, index, response, :][:, selected].mean(1)
                lower, upper = np.quantile(estimates, [.025, .975])
                window_rows.append(dict(analysis=name, response=['reconstructed', 'observed'][response],
                    window=window, start_s=start, stop_s=stop, mean_adjustment=values[index, selected].mean(),
                    lower_95=lower, upper_95=upper))
    pd.concat(rows).to_csv(output / 'response_adjustments.csv', index=False)
    windows = pd.DataFrame(window_rows)
    windows.to_csv(output / 'window_adjustments.csv', index=False)
    pd.DataFrame(latent_steps.T, columns=names).rename_axis('latent_dimension').to_csv(output / 'latent_steps.csv')

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained', sharex=True)
    reference = decoded.mean(0)
    traversals = []
    for index, name in enumerate(names):
        left, right = axes[index]
        for fraction, color, label in [(-.5, '#7b3294', f'More dorsal (−{cfg.step_um/2:g} µm)'),
                                        (0, '#555555', 'Reference'),
                                        (.5, '#008837', f'More ventral (+{cfg.step_um/2:g} µm)')]:
            curve = reference + fraction * adjustments[index]
            left.plot(time, curve, color=color, lw=2, label=label)
            traversals.append(pd.DataFrame(dict(analysis=name, offset_um=fraction*cfg.step_um, time_s=time,
                                                normalized_response_difference=curve)))
        left.set(title=name + '\nFitted latent traversal', ylabel='Reconstructed reward − omission')
        left.legend(fontsize=9)
        right.fill_between(time, bounds[0, index, 0], bounds[1, index, 0], color='#0072b2', alpha=.18,
                           label='95% pointwise site-bootstrap interval')
        right.plot(time, adjustments[index], color='#0072b2', lw=2, label='Decoded latent step')
        right.plot(time, observed_adjustments[index], color='#d55e00', ls='--', lw=1.5, label='Trend in observed responses')
        right.set(title=f'Response adjustment associated with +{cfg.step_um:g} µm DV', ylabel='Change in reward − omission contrast')
        right.legend(fontsize=8)
        for ax in [left, right]:
            ax.axhline(0, color='gray', lw=.7)
            ax.axvline(0, color='gray', lw=.7, ls=':')
            ax.set(xlabel='Time from bout onset (s)', xlim=(time[0]-.05, time[-1]+.05))
    left_limits = np.array([ax.get_ylim() for ax in axes[:, 0]])
    right_limits = np.array([ax.get_ylim() for ax in axes[:, 1]])
    for row in axes:
        row[0].set_ylim(left_limits[:, 0].min(), left_limits[:, 1].max())
        row[1].set_ylim(right_limits[:, 0].min(), right_limits[:, 1].max())
    fig.suptitle('What response-shape change accompanies a ventral latent step?\nNormalized, baseline-relative responses · positive adjustment means a larger reward-minus-omission contrast', fontsize=14)
    fig.savefig(output / 'dv_response_adjustments.png', dpi=cfg.plot_dpi)
    plt.close(fig)
    pd.concat(traversals).to_csv(output / 'fitted_traversals.csv', index=False)

    # Keep each region's reference response, applying the common adjusted DV slope.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained', sharey=True)
    for ax, label in zip(axes, ['CP', 'ACB']):
        selected = units.ccf_acronym.eq(label).to_numpy()
        center = dv_mm[selected].mean() * 1000
        for fraction, color in [(-.5, '#7b3294'), (0, '#555555'), (.5, '#008837')]:
            coordinate = center + fraction * cfg.step_um
            if not units.ccf_dv[selected].min() <= coordinate <= units.ccf_dv[selected].max():
                raise ValueError('Requested traversal extends beyond a region’s sampled DV range')
            ax.plot(time, decoded[selected].mean(0) + fraction*adjustments[1], color=color,
                    label=f'DV {coordinate:.0f} µm', lw=2)
        ax.axhline(0, color='gray', lw=.7)
        ax.axvline(0, color='gray', lw=.7, ls=':')
        ax.set(title=f'{label}: common region-adjusted DV slope', xlabel='Time from bout onset (s)',
               ylabel='Reconstructed reward − omission')
        ax.legend()
    fig.suptitle('Regional reference curves with the same fitted within-region DV adjustment')
    fig.savefig(output / 'regional_dv_traversals.png', dpi=cfg.plot_dpi)
    plt.close(fig)

    methods = (f'{len(units)} neurons at {len(site_rows)} CCF sites; checkpoint epoch {checkpoint["epoch"]}. '
        'All saved reward and omission trial means are reused. Outcome difference d = mean(reward latent) − mean(omission latent). '
        'Overall direction: ordinary least squares d ~ intercept + DV in millimeters. Adjusted direction: d ~ intercept + ACB indicator + DV; '
        'this assumes a common DV slope within the two regions. Each neuron has equal weight. '
        f'The plotted step is the fitted latent slope multiplied by {step_mm:g} mm; increasing DV is ventral. '
        'It describes average latent change associated with DV, not a step optimized to increase a DV predictor. '
        'Applying the final decoder weight gives the exact normalized response adjustment; the decoder bias cancels. '
        'Agreement with direct regression of decoded response curves was verified numerically. '
        'Both left panels use the mean reconstructed contrast as the reference. The overall reference corresponds to mean DV; '
        'the adjusted reference holds regional offsets fixed and averages paths centered at each region’s mean DV. '
        'The regional figure retains CP and ACB reference curves separately. These are fitted paths, not individual observed neurons. '
        f'Uncertainty: {cfg.bootstrap_samples} resamples of CCF sites within each region, keeping neurons at the same site together; '
        '95% percentile intervals are pointwise, not simultaneous across time. Sites may still be spatially dependent. '
        'Intervals condition on this recording, the trained model, and the saved trial averages; they omit model-training and trial-sampling uncertainty. '
        'Dashed orange curves are separate fits to observed normalized outcome contrasts. '
        'The early and late window summaries are exploratory descriptions, not prespecified confirmatory tests. '
        'Responses are baseline-relative changes divided by fixed per-neuron scales, not Hz. '
        'A difference-vector step does not uniquely identify separate reward and omission changes. '
        'These observational trends are not causal anatomical manipulations, do not guarantee realizable latent states, and do not control choice or bout duration.')
    html = '<!doctype html><meta charset="utf-8"><title>DV latent traversal and response adjustment</title>'
    html += '<style>body{font:16px system-ui;max-width:1500px;margin:30px auto;padding:0 24px;line-height:1.6}img{width:100%}td,th{padding:8px;text-align:right}</style>'
    introduction = ('<p>The overall ventral trend reduces the reward–omission contrast most clearly around 0.8–1.2 seconds. '
        'After accounting for CP/ACB, the fitted ventral step deepens the early negative phase and increases the later positive phase. '
        'The adjusted early and late window intervals both include zero: this is an uncertain candidate pattern, not an established within-region gradient.</p>'
        '<p>Left: fitted responses for a dorsal reference, midpoint, and ventral reference. Right: the isolated adjustment for a +500 µm step, '
        'with uncertainty. Positive values mean reward becomes larger relative to omission; negative values mean reward becomes smaller relative to omission. '
        'All values are in normalized model units.</p>')
    html += '<h1>DV-associated latent steps and response changes</h1>' + introduction
    for name, title in [('dv_response_adjustments', 'Overall and region-adjusted response changes'),
                        ('regional_dv_traversals', 'Separate regional reference curves')]:
        html += f'<h2>{title}</h2><a href="{name}.png"><img src="{name}.png" alt="{title}"></a>'
    html += '<h2>Exploratory window averages</h2>' + windows.round(4).to_html(index=False)
    html += '<details><summary>Methods and interpretation limits</summary><p>' + methods + '</p></details>'
    (output / 'index.html').write_text(html)
    print(windows.round(5).to_string(index=False), flush=True)
    print(f'Completed: {output / "index.html"}', flush=True)
