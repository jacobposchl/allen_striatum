"""Describe PCA variance and single-PC D1/D2 rank separation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def run(source):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(source)/'joint_outcome_difference'
    frame = pd.read_csv(output/'joint_outcome_difference_pca_coordinates.csv')
    variance = pd.read_csv(output/'joint_outcome_difference_pca_variance.csv')
    tagged = frame[frame.cell_type.isin(['D1', 'D2'])].copy()
    fields = [f'pc_{i}' for i in range(1, 11)]
    if tagged.duplicated(['session', 'unit_id']).any() or not np.isfinite(tagged[fields]).all().all():
        raise ValueError('Expected unique neurons with finite PC scores')
    np.testing.assert_allclose(variance.variance_explained.sum(), 1, atol=1e-10)
    groups = [(session, group) for session, group in tagged.groupby('session')
              if group.cell_type.nunique() == 2]
    rows, session_rows = [], []
    for pc, field in enumerate(fields, 1):
        pooled = roc_auc_score(tagged.cell_type.eq('D1'), tagged[field])
        session_aucs = []
        for session, group in groups:
            auc = roc_auc_score(group.cell_type.eq('D1'), group[field])
            session_aucs.append(auc)
            session_rows.append(dict(pc=pc, session=session, d1=int(group.cell_type.eq('D1').sum()),
                                     d2=int(group.cell_type.eq('D2').sum()), signed_auc_d1_higher=auc))
        within = float(np.mean(session_aucs))
        # Average signed AUCs first: a single PC direction must hold across sessions.
        rows.append(dict(pc=pc, variance_explained=variance.iloc[pc-1].variance_explained,
                         pooled_signed_auc_d1_higher=pooled, pooled_auc=max(pooled, 1-pooled),
                         within_session_signed_auc_d1_higher=within, within_session_auc=max(within, 1-within),
                         sessions_with_both_types=len(groups)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output/'joint_difference_pca_d1_d2_metrics.csv', index=False)
    pd.DataFrame(session_rows).to_csv(output/'joint_difference_pca_d1_d2_by_session.csv', index=False)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    axes[0].plot(variance.pc, 100*variance.variance_explained, color='#365C99', lw=1.8)
    axes[0].set(title='Variance explained · all 256 PCs', xlabel='Principal component',
                ylabel='Variance explained (%)', xlim=(1, len(variance)), ylim=(0, 27))
    axes[1].bar(metrics.pc, 100*metrics.variance_explained, color='#365C99', width=.7)
    for row in metrics.itertuples():
        axes[1].text(row.pc, row.variance_explained*100+.4, f'{row.variance_explained:.1%}',
                     ha='center', fontsize=8)
    axes[1].set(title=f'First 10 PCs · {variance.iloc[9].cumulative_variance_explained:.1%} total',
                xlabel='Principal component', ylabel='Variance explained (%)', xticks=range(1, 11), ylim=(0, 28))
    for offset, field, label, color in [(-.19, 'pooled_auc', 'All tagged neurons', '#82559C'),
                                      (.19, 'within_session_auc', f'Within session · mean of {len(groups)} sessions', '#27877E')]:
        axes[2].bar(metrics.pc+offset, metrics[field]-.5, bottom=.5, width=.36, color=color, label=label)
        for pc, value in zip(metrics.pc, metrics[field]):
            axes[2].text(pc+offset, value+.008, f'{value:.2f}', ha='center', fontsize=7, rotation=90)
    axes[2].axhline(.5, color='#637080', linestyle='--', linewidth=1)
    axes[2].set(title='D1 versus D2 · each PC separately', xlabel='Principal component',
                ylabel='Direction-independent ROC AUC', xticks=range(1, 11), ylim=(.48, 1.02))
    axes[2].legend(frameon=False, fontsize=9, loc='upper right')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Reward − omission joint latents · PCA variance and D1/D2 separation', fontsize=19, weight='bold')
    fig.text(.5, .9, f'PCA fitted on {len(frame):,} neurons · separation uses '
             f'{tagged.cell_type.eq("D1").sum()} D1 and {tagged.cell_type.eq("D2").sum()} D2 neurons',
             ha='center', fontsize=12)
    fig.text(.045, .035,
             'AUC = max(AUC, 1 − AUC): 0.5 means no rank separation; 1 means complete rank separation. Each bar uses one PC, not cumulative PCs.\n'
             'Within-session: compute D1-higher AUC in each session, average sessions equally, then choose direction once. Single-type sessions excluded.\n'
             'Descriptive separation of the existing representation, not held-out classification accuracy. PCA uses centered, unscaled 256D difference vectors.',
             fontsize=10, color='#526171')
    fig.subplots_adjust(left=.045, right=.98, top=.8, bottom=.23, wspace=.27)
    fig.savefig(output/'joint_difference_pca_variance_d1_d2.png', dpi=180, facecolor='white')
    plt.close(fig)
    print(metrics[['pc', 'variance_explained', 'pooled_auc', 'within_session_auc']].to_string(index=False), flush=True)
    print(f'Saved {output}/joint_difference_pca_variance_d1_d2.png', flush=True)
