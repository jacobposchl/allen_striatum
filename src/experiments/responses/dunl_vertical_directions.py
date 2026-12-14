"""Angle-distribution controls and response curves at opposite ends of unit axes."""
import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from src.data.io import resolve, require_compute
from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_shape_directions import pack, covariances, principal_axes


def run(cfg, repeats=1000):
    require_compute()
    if repeats < 1:
        raise ValueError('At least one shuffle is required')
    source = resolve(cfg.output)
    output = source / 'vertical_directions'
    output.mkdir(parents=True, exist_ok=True)
    saved = OmegaConf.load(source / 'config.yaml')
    embedding_cfg = OmegaConf.load(resolve(cfg.source) / 'config.yaml')
    for config in (saved, embedding_cfg):
        if OmegaConf.to_container(config.unit_filters) != load_unit_filters():
            raise ValueError('Source cohort differs from current shared filters')
    units = pd.read_csv(source / 'neuron_axes.csv')
    table = pd.read_csv(resolve(cfg.source) / 'trial_coordinates.csv')
    points, valid = pack(table, ['umap_1', 'umap_2'], units.unit_index.to_numpy())
    # Axes are unoriented: center horizontal at zero to join the 0/180-degree ends.
    angles = (units.axis_angle_deg.to_numpy() + 90) % 180 - 90
    vertical = np.abs(angles) >= 67.5
    horizontal = np.abs(angles) < 22.5
    bins = np.linspace(-90, 90, 19)
    rng = np.random.default_rng(96)
    recording_groups = [np.flatnonzero(units.recording_file.eq(r))
                        for r in units.recording_file.unique()]
    histograms, null_rows = [], []
    for repeat in range(repeats):
        shuffled = points.copy()
        for rows in recording_groups:
            values = points[rows][valid[rows]]
            subset = shuffled[rows].copy()
            subset[valid[rows]] = values[rng.permutation(len(values))]
            shuffled[rows] = subset
        covariance, _ = covariances(shuffled, valid)
        axes = principal_axes(covariance)
        shuffled_angles = (np.degrees(np.arctan2(axes[:, 1], axes[:, 0])) + 90) % 180 - 90
        histograms.append(np.histogram(shuffled_angles, bins)[0])
        null_rows.append(dict(repeat=repeat,
                              vertical_units=int((np.abs(shuffled_angles) >= 67.5).sum()),
                              horizontal_units=int((np.abs(shuffled_angles) < 22.5).sum())))
    null = pd.DataFrame(null_rows)
    null.to_csv(output / 'angle_shuffle_counts.csv', index=False)
    histograms = np.asarray(histograms)
    histogram = pd.DataFrame(dict(angle_center_deg=(bins[:-1] + bins[1:]) / 2,
                                  observed=np.histogram(angles, bins)[0],
                                  shuffled_mean=histograms.mean(axis=0),
                                  shuffled_low=np.quantile(histograms, .025, axis=0),
                                  shuffled_high=np.quantile(histograms, .975, axis=0)))
    histogram.to_csv(output / 'angle_histogram.csv', index=False)
    vertical_units = units.loc[vertical].sort_values('heldout_axis_capture', ascending=False)
    biology = pd.read_csv(resolve('results/experiments/dunl_shape_biology/neuron_biology.csv'))
    vertical_units = vertical_units.merge(biology[['unit_index', 'shape_outcome_q']],
                                         on='unit_index', how='left', validate='one_to_one')
    vertical_units.to_csv(output / 'vertical_units.csv', index=False)
    summaries = []
    for field in ['label', 'ccf_acronym', 'animal']:
        for value, group in units.assign(vertical=vertical).groupby(field):
            summaries.append(dict(field=field, value=value, units=len(group),
                                  vertical_units=int(group.vertical.sum()),
                                  vertical_percent=100 * group.vertical.mean()))
    pd.DataFrame(summaries).to_csv(output / 'vertical_group_counts.csv', index=False)

    cached = np.load(resolve(cfg.cache))
    if str(cached['fingerprint']) != embedding_cfg.resolved.source_fingerprint:
        raise ValueError('Response cache does not match the plotted trials')
    rates = cached['rates'][table.cache_row.to_numpy()]
    centered = rates - rates.mean(axis=1, keepdims=True)
    normalized = centered / np.maximum(np.sqrt((centered**2).mean(axis=1, keepdims=True)), 1e-12)
    times = cached['times']
    chosen = vertical_units.head(3)
    draw(histogram, vertical, horizontal, null, units, table, normalized, times, chosen, output)
    resolved = dict(seed=96, repeats=repeats, unit_filters=OmegaConf.to_container(saved.unit_filters),
                    source_fingerprint=str(cached['fingerprint']),
                    angle_definition='Unoriented axis; horizontal = 0 modulo 180 degrees',
                    vertical_definition='Within 22.5 degrees of vertical, selected after inspecting the histogram',
                    null='Shuffle trial identities within recording, preserving each unit sample size and recording point cloud',
                    vertical_units=int(vertical.sum()), horizontal_units=int(horizontal.sum()),
                    shuffled_vertical_mean=float(null.vertical_units.mean()),
                    shuffled_vertical_95pct=np.quantile(null.vertical_units, [.025, .975]).tolist(),
                    shuffled_horizontal_mean=float(null.horizontal_units.mean()),
                    vertical_count_exploratory_p=float((1 + (null.vertical_units >= vertical.sum()).sum()) / (repeats + 1)),
                    vertical_units_above_75pct=int((vertical_units.heldout_axis_capture > .75).sum()),
                    example_selection='Three highest held-out axis captures among vertical units',
                    endpoint_curves='Mean of five trials at each end of the fitted unit axis; descriptive selection on the same curves')
    OmegaConf.save(OmegaConf.create(resolved), output / 'config.yaml')
    print(OmegaConf.to_yaml(OmegaConf.create(resolved)))
    print(vertical_units.head(8)[['unit_index', 'label', 'ccf_acronym', 'axis_angle_deg',
                                 'heldout_axis_capture', 'shape_outcome_q']].to_string(index=False))


def draw(histogram, vertical, horizontal, null, units, table, curves, times, chosen, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    ax = axes[0]
    ax.bar(histogram.angle_center_deg, histogram.observed, width=9, color='#527e99', label='Observed units')
    ax.plot(histogram.angle_center_deg, histogram.shuffled_mean, color='.25', label='Shuffled identities')
    ax.fill_between(histogram.angle_center_deg, histogram.shuffled_low,
                    histogram.shuffled_high, color='.4', alpha=.18)
    ax.set(xlabel='Axis angle (degrees)', ylabel='Number of units',
           xticks=[-90, -45, 0, 45, 90], title='Horizontal preference; joined 0° / 180° ends')
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    observed = [horizontal.sum(), vertical.sum()]
    shuffled = [null.horizontal_units.mean(), null.vertical_units.mean()]
    ax.bar(np.arange(2) - .17, observed, width=.34, color='#527e99', label='Observed')
    ax.bar(np.arange(2) + .17, shuffled, width=.34, color='.7', label='Shuffled')
    for i, (a, b) in enumerate(zip(observed, shuffled)):
        ax.text(i - .17, a + 10, str(a), ha='center')
        ax.text(i + .17, b + 10, f'{b:.0f}', ha='center')
    ax.set(xticks=[0, 1], xticklabels=['Near horizontal', 'Near vertical'],
           ylabel='Number of units', ylim=(0, 620), title='Equal-width orientation bands (±22.5°)')
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis='y', alpha=.12)
        ax.set_axisbelow(True)
    fig.savefig(output / 'angle_distribution_control.png', dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(chosen), figsize=(11, 6), layout='constrained')
    endpoint_rows = []
    colors = ['#547aa1', '#ac6844']
    for column, (_, unit) in enumerate(chosen.iterrows()):
        indices = np.flatnonzero(table.unit_index.eq(unit.unit_index))
        coordinates = table.iloc[indices][['umap_1', 'umap_2']].to_numpy()
        coordinates -= coordinates.mean(axis=0)
        direction = np.array([unit.axis_x, unit.axis_y])
        if direction[1] < 0:
            direction *= -1
        scores = coordinates @ direction
        order = np.argsort(scores)
        ends = [order[:5], order[-5:]]
        ax = axes[0, column]
        ax.scatter(*coordinates.T, color='.75', s=22)
        for endpoint, color in zip(ends, colors):
            ax.scatter(*coordinates[endpoint].T, color=color, s=32)
        span = np.array([scores.min(), scores.max()])[:, None] * direction[None]
        ax.plot(*span.T, color='.3', lw=1)
        ax.set(aspect='equal', xlabel='UMAP 1 (centered)', ylabel='UMAP 2 (centered)',
               title=f'Unit {int(unit.unit_index)} · {unit.label} · {unit.ccf_acronym}\n'
                     f'{unit.axis_angle_deg:.0f}° axis · {100*unit.heldout_axis_capture:.0f}% held-out capture')
        ax = axes[1, column]
        for label, endpoint, color in zip(['Lower end', 'Upper end'], ends, colors):
            selected_curves = curves[indices[endpoint]]
            ax.plot(times, selected_curves.T, color=color, alpha=.16, lw=.7)
            mean = selected_curves.mean(axis=0)
            ax.plot(times, mean, color=color, label=label, lw=2)
            for time, response in zip(times, mean):
                endpoint_rows.append(dict(unit_index=int(unit.unit_index), endpoint=label,
                                          time_s=time, normalized_response=response))
        ax.axvline(0, color='.5', ls=':', lw=.8)
        ax.axhline(0, color='.6', lw=.6)
        ax.set(xlabel='Time from go cue (s)', ylabel='Normalized response', xticks=[0, 1, 2, 3, 4, 5])
        ax.grid(alpha=.12)
        if column == 0:
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / 'vertical_neuron_response_changes.png', dpi=190)
    plt.close(fig)
    pd.DataFrame(endpoint_rows).to_csv(output / 'example_endpoint_curves.csv', index=False)
