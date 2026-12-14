"""Anatomical locations of positive units, retaining native CCF coordinates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(output):
    rates = pd.read_csv(output / 'unit_firing_rates.csv')
    selected = rates.loc[rates.pre_action | rates.post_outcome].copy()
    columns = ['global_unit_id', 'id', 'ccf_ap', 'ccf_ml', 'ccf_dv', 'device_name', 'drift_ptp']
    metadata = pd.concat([pd.read_csv(path)[columns]
                          for path in sorted((output / 'cache').glob('*/units.csv'))], ignore_index=True)
    selected = selected.merge(metadata, on='global_unit_id', how='left', validate='one_to_one')
    if not np.isfinite(selected[['ccf_ap', 'ccf_ml', 'ccf_dv']].to_numpy()).all():
        raise ValueError('Some selected units have unavailable CCF coordinates')
    if selected.drift_ptp.isna().any() or not selected.sorting.isin(['sua', 'mua']).all():
        raise ValueError('Unit selection does not match the current quality filters')
    selected['response_group'] = np.where(selected.pre_action & selected.post_outcome, 'Both',
                                         np.where(selected.pre_action, 'Action only', 'Outcome only'))
    selected.to_csv(output / 'action_outcome_anatomy.csv', index=False)
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True, layout='constrained')
    for ax, coordinate, label in zip(axes, ['ccf_ml', 'ccf_ap'],
                                      ['Medial–lateral CCF (µm)', 'Anterior–posterior CCF (µm)']):
        for name, color in [('Action only', '#3574a5'), ('Outcome only', '#d47c35'), ('Both', '#8e58a5')]:
            part = selected.loc[selected.response_group.eq(name)]
            ax.scatter(part[coordinate], part.ccf_dv, s=65, color=color, edgecolors='white',
                       linewidths=.65, alpha=.85, label=f'{name} (n={len(part)})')
        ax.set_xlabel(label)
        ax.set_ylabel('Dorsal–ventral CCF (µm)')
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
        ax.ticklabel_format(style='plain', useOffset=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(output / 'action_outcome_anatomy.png', dpi=200)
    plt.close(fig)
    print(selected.groupby(['response_group', 'region']).size().to_string())
    print(f'Saved two CCF views of {len(selected)} unique units; no missing coordinates.')
