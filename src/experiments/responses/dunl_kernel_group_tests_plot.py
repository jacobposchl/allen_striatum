"""Animal-level paired estimates and equal-animal means for the matched kernel tests."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from src.data.unit_filters import load_unit_filters
from src.experiments.responses.dunl_kernel_occupancy_plot import CELL_COLORS, REGION_COLORS


def draw(source, comparisons=None):
    cfg = OmegaConf.load(source/'config.yaml')
    if OmegaConf.to_container(cfg.unit_filters) != load_unit_filters():
        raise ValueError('Statistical results use different unit eligibility filters')
    tests = pd.read_csv(source/'kernel_tests.csv')
    animals = pd.read_csv(source/'animal_effects.csv')
    global_tests = pd.read_csv(source/'global_tests.csv')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.facecolor': 'white'})
    comparisons = comparisons or [
        ('CP minus ACB', 'rate matched', ['CP', 'ACB'], REGION_COLORS,
         'Anatomical comparison', 'anatomy_comparison.png'),
        ('D1 minus D2', 'rate matched', ['D1', 'D2'], CELL_COLORS,
         'Cell-type comparison', 'cell_type_comparison.png'),
        ('Reward minus omission', 'choice + probability + trial block', ['Reward', 'Omission'],
         {'Reward': '#368c72', 'Omission': '#885fa5'}, 'Reward versus omission', 'reward_omission_comparison.png')]
    for comparison, control, labels, colors, title, filename in comparisons:
        selected = tests[(tests.comparison == comparison) & (tests.control == control)].sort_values('kernel')
        paired = animals[(animals.comparison == comparison) & (animals.control == control)]
        overall = global_tests[(global_tests.comparison == comparison) & (global_tests.control == control)]
        if len(selected) != 8 or len(overall) != 1:
            raise ValueError('Expected eight kernel tests and one global comparison')
        fig, axes = plt.subplots(4, 2, figsize=(8.4, 9), layout='constrained')
        fig.suptitle(f'{title} · overall adjusted p = {overall.holm_p.iloc[0]:.3f}', fontsize=13)
        for ax, test in zip(axes.flat, selected.itertuples()):
            local = paired[paired.kernel == test.kernel].sort_values('animal')
            values = local[['positive_share_pct', 'negative_share_pct']].to_numpy()
            mean = np.array([test.positive_share_pct, test.negative_share_pct])
            np.testing.assert_allclose(values.mean(axis=0), mean, atol=1e-9)
            if len(local) != int(test.animals) or not np.isfinite(values).all():
                raise ValueError('Paired animal estimates do not match the tested cohort')
            for pair in values:
                ax.plot([0, 1], pair, 'o-', color='#b5b5b5', lw=1, ms=3.5, alpha=.8, zorder=2)
            ax.plot([0, 1], mean, color='#444444', lw=1.7, zorder=3)
            ax.scatter([0, 1], mean, c=[colors[label] for label in labels], s=85,
                       edgecolor='white', linewidth=.7, zorder=4)
            ax.set(title=f'Kernel {test.kernel} · q = {test.fdr_q:.3f}',
                   xticks=[0, 1], xticklabels=labels, xlim=(-.35, 1.35),
                   ylim=(0, max(values.max(), mean.max())*1.17), ylabel='Kernel usage (%)')
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis='x', length=0)
            ax.grid(axis='y', alpha=.15)
        path = source/filename
        fig.savefig(path, dpi=200, bbox_inches='tight', pad_inches=.08)
        plt.close(fig)
        print(f'Saved {path}', flush=True)
