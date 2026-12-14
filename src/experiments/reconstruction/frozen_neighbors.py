"""Comparable nearest-neighbor diagnostics for saved fixed-mask trial latents."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def label_agreement(values, frame, neighbors=15):
    if len(frame) != len(values) or len(values) <= neighbors or not np.isfinite(values).all():
        raise ValueError('Need finite, aligned embeddings and more trials than neighbors')
    if (np.linalg.norm(values, axis=1) == 0).any():
        raise ValueError('Cosine neighbors require nonzero vectors')
    index = NearestNeighbors(n_neighbors=neighbors+1, metric='cosine', n_jobs=4).fit(values)
    candidates = index.kneighbors(values, return_distance=False)
    nearest = np.stack([row[row != i][:neighbors] for i, row in enumerate(candidates)])
    metrics = []
    for field in ['session', 'animal', 'outcome_label', 'choice_label']:
        labels = frame[field].to_numpy()
        agreement = (labels[nearest] == labels[:, None]).mean(1)
        chance = (frame[field].map(frame[field].value_counts()).to_numpy()-1)/(len(frame)-1)
        metrics.append(dict(grouping=field, neighbors=neighbors, agreement=float(agreement.mean()),
                            random_expectation=float(chance.mean())))
    labels = frame.session.to_numpy()
    per_trial = pd.DataFrame(dict(session=labels,
        same_session_fraction=(labels[nearest] == labels[:, None]).mean(1)))
    per_session = per_trial.groupby('session', sort=False).agg(
        trials=('same_session_fraction', 'size'), agreement=('same_session_fraction', 'mean')).reset_index()
    per_session['random_expectation'] = (per_session.trials-1)/(len(frame)-1)
    return pd.DataFrame(metrics), per_session


def update_neighbors(output, epoch):
    output = Path(output)
    epoch_dir = output/'epochs'/f'epoch_{epoch:02d}'
    inventory = pd.read_csv(output/'recordings.csv', dtype={'session': str})
    frames, arrays = [], []
    for item in inventory.itertuples():
        frame = pd.read_csv(output/'recordings'/item.session/'trials.csv')
        frame['session'] = item.session
        frame['animal'] = item.recording_id.split('_')[0]
        frame['outcome_label'] = np.where(frame.rewarded.eq(1), 'Reward', 'Omission')
        frame['choice_label'] = np.where(frame.animal_response.eq(0), 'Left', 'Right')
        with np.load(epoch_dir/f'{item.session}_embeddings.npz') as saved:
            values = saved['trial_latents'].copy()
        if len(frame) != len(values):
            raise ValueError('Trial identities and embeddings disagree')
        frames.append(frame); arrays.append(values)
    frame = pd.concat(frames, ignore_index=True)
    metrics, per_session = label_agreement(np.concatenate(arrays), frame)
    for table, name in [(metrics, 'neighbor_label_agreement.csv'), (per_session, 'session_neighbor_agreement.csv')]:
        table.insert(0, 'epoch', epoch)
        table.to_csv(epoch_dir/name, index=False)
    for name in ['neighbor_label_agreement.csv', 'session_neighbor_agreement.csv']:
        paths = sorted((output/'epochs').glob(f'epoch_*/{name}'))
        combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        combined = combined.sort_values(['epoch', 'grouping' if 'grouping' in combined else 'session'])
        combined.to_csv(output/name, index=False)
    plot_neighbor_history(output)
    session = metrics[metrics.grouping.eq('session')].iloc[0]
    print(f'Epoch {epoch} neighbors: same-session={session.agreement:.2%}, chance={session.random_expectation:.2%} (cosine k=15; {len(frame)} fixed trials)', flush=True)
    return {'neighbor_same_session': float(session.agreement),
            'neighbor_session_chance': float(session.random_expectation)}


def plot_neighbor_history(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    table = pd.read_csv(output/'neighbor_label_agreement.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panels = [('session', '#2378B5', 'Session'), ('animal', '#82559C', 'Animal'),
              ('outcome_label', '#319A78', 'Outcome'), ('choice_label', '#E58928', 'Choice')]
    for i, (field, color, title) in enumerate(panels):
        rows = table[table.grouping.eq(field)].sort_values('epoch')
        ax = axes[0 if i < 2 else 1]
        ax.plot(rows.epoch, rows.agreement*100, 'o-', color=color, ms=4, label=title)
        ax.plot(rows.epoch, rows.random_expectation*100, '--', color=color, alpha=.55, lw=1,
                label=f'{title} chance')
    for ax, title in zip(axes, ['Session and animal grouping', 'Task-label grouping']):
        ax.set(title=title, xlabel='Training epoch', ylabel='Neighbors sharing label (%)', ylim=(0, 100))
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.15)
    fig.suptitle('Trial-latent nearest neighbors across training', fontsize=17, weight='bold')
    fig.text(.06, .025, 'Cosine k = 15 in the original 64D trial space; self excluded. Same trials, fixed masks and cohort at every epoch.\nDashed lines: expected agreement for random neighbors. Familiar-trial diagnostics, not held-out generalization.', fontsize=10, color='#526171')
    fig.subplots_adjust(left=.07, right=.98, bottom=.21, top=.85, wspace=.25)
    fig.savefig(output/'neighbor_agreement_over_epochs.png', dpi=180, facecolor='white')
    plt.close(fig)
