"""Single-panel cell-type view of existing joint UMAP coordinates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_cp_trials(frame, path, seed=42):
    colors = {'D1': '#8638a6', 'D2': '#138a4c', 'Unlabeled': '#bdbdbd'}
    points = frame.sample(frac=1, random_state=seed)
    if not points.cell_type.isin(colors).all():
        raise ValueError('Unexpected cell-type labels.')
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    ax.scatter(points.umap_1, points.umap_2, c=points.cell_type.map(colors),
        s=1.1, alpha=.65, linewidths=0, rasterized=True)
    handles = [Line2D([], [], marker='o', linestyle='', color=color, label=label,
        markersize=7) for label, color in colors.items()]
    ax.legend(handles=handles, loc='upper right', frameon=False)
    ax.set_title('December 10 · CP joint representation\n1 dot = 1 neuron in 1 trial', fontsize=15)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', xticks=[], yticks=[])
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=220)
    plt.close(fig)
