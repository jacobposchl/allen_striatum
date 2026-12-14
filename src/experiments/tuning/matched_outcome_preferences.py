"""Matched ipsi/contra outcome preferences and trial-block uncertainty."""
import numpy as np


def trial_block_intervals(changes, trials, hemispheres, repeats=1000, block_trials=20, seed=0):
    """Resample the same chronological blocks for all neurons and both choice sides."""
    if repeats < 100 or block_trials < 1:
        raise ValueError('Require at least 100 resamples and positive block length')
    _, blocks = np.unique(trials.stored_trial_index.to_numpy()//block_trials, return_inverse=True)
    n_blocks = blocks.max()+1
    if n_blocks < 4:
        raise ValueError('Too few temporal blocks for resampling')
    condition = 2*trials.animal_response.to_numpy(int)+trials.rewarded.to_numpy(int)
    counts = np.zeros((n_blocks, 4))
    sums = np.zeros((n_blocks, 4, changes.shape[1]))
    np.add.at(counts, (blocks, condition), 1)
    np.add.at(sums, (blocks, condition), changes)
    rng = np.random.default_rng(seed)
    accepted, total = [], 0
    for _ in range(100):
        weights = rng.multinomial(n_blocks, np.full(n_blocks, 1/n_blocks), size=repeats-total)
        weights = weights[(weights @ counts > 0).all(axis=1)]
        accepted.append(weights)
        total += len(weights)
        if total == repeats:
            break
    else:
        raise ValueError('Cannot resample with support for every choice/outcome condition')
    weights = np.concatenate(accepted)
    means = np.einsum('bk,kcn->bcn', weights, sums, optimize=True)/(weights @ counts)[:, :, None]
    left, right = means[:, 1]-means[:, 0], means[:, 3]-means[:, 2]
    if not np.isin(hemispheres, ['Left', 'Right']).all():
        raise ValueError('Unknown hemisphere')
    ipsi = np.where(hemispheres[None, :] == 'Left', left, right)
    contra = np.where(hemispheres[None, :] == 'Left', right, left)
    result = {}
    for name, values in [('ipsi', ipsi), ('contra', contra), ('contra_minus_ipsi', contra-ipsi)]:
        result[name+'_ci_low'], result[name+'_ci_high'] = np.quantile(values, [.025, .975], axis=0)
    return result


def plot_matched(frame, output, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'Untagged': '#B8BDC4', 'D1': '#287CB3', 'D2': '#DE8535'}
    types = frame.label.replace({'Unlabeled': 'Untagged'})
    if not types.isin(colors).all():
        raise ValueError('Unexpected cell-type label')
    data = frame.copy()
    data['cell_type'] = types
    values = data[['ipsi_difference_hz', 'contra_difference_hz', 'ipsi_ci_low', 'ipsi_ci_high',
                   'contra_ci_low', 'contra_ci_high']].to_numpy()
    limit = np.ceil(np.abs(values).max()/5)*5+1
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, extent, title in zip(axes, [limit, 5], ['Full range', 'Zoom: ±5 Hz']):
        for kind in colors:
            selected = data.loc[data.cell_type.eq(kind)]
            x, y = selected.ipsi_difference_hz, selected.contra_difference_hz
            # Endpoints are drawn directly: percentile intervals need not contain the point estimate.
            ax.hlines(y, selected.ipsi_ci_low, selected.ipsi_ci_high, color=colors[kind],
                      alpha=.13 if kind == 'Untagged' else .23, linewidth=.5)
            ax.vlines(x, selected.contra_ci_low, selected.contra_ci_high, color=colors[kind],
                      alpha=.13 if kind == 'Untagged' else .23, linewidth=.5)
        # Draw untagged first; interleave tagged cells to avoid privileging D1 or D2.
        order = data.sample(frac=1, random_state=0).sort_values('cell_type', key=lambda x:x.ne('Untagged'), kind='stable')
        ax.scatter(order.ipsi_difference_hz, order.contra_difference_hz,
                   c=order.cell_type.map(colors), s=np.where(order.cell_type.eq('Untagged'), 10, 19),
                   alpha=.8, linewidths=0)
        ax.axhline(0, color='#666666', lw=.8)
        ax.axvline(0, color='#666666', lw=.8)
        ax.plot([-extent, extent], [-extent, extent], '--', color='#BBBBBB', lw=.8)
        ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect='equal', title=title,
               xlabel='Ipsi: reward − omission response (Hz)',
               ylabel='Contra: reward − omission response (Hz)')
        ax.spines[['top', 'right']].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', color=colors[k], label=f'{k} ({types.eq(k).sum():,})')
               for k in ['D1', 'D2', 'Untagged']]
    handles.append(Line2D([], [], color='#999999', lw=1, label='95% trial-block bootstrap interval'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .91), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f'Matched-neuron outcome preferences · {window.replace("_", "–")} after outcome', fontsize=17)
    fig.subplots_adjust(left=.075, right=.98, bottom=.12, top=.80, wspace=.25)
    path = output/f'matched_outcome_preferences_cell_type_{window}.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Saved {path}', flush=True)
