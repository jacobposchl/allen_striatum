"""Append a latent distance matrix and recording-domain bar to the behavior overview."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dynamic_distance_matrix.yaml')
    args = parser.parse_args()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    from omegaconf import OmegaConf
    from scripts.plot_session_behavior_overview import load_behavior, draw
    from src.experiments.forecasting.dynamic_distance_matrix import create_figure
    import matplotlib.pyplot as plt

    cfg = OmegaConf.load(args.config)
    trials, selected, events, speed, counts, edges, audit = load_behavior('behavior')
    fig, axes, output = create_figure(cfg, audit)
    time_limits, time_ticks = axes[-1].get_xlim(), axes[-1].get_xticks()
    draw(trials, selected, events, speed, edges, audit, fig=fig, axes=axes)
    axes[-1].set_xlabel('')
    axes[-1].set_xticks(time_ticks)
    axes[-1].set_xlim(time_limits)
    fig.savefig(output / 'behavior_latent_distance_matrix.png', dpi=cfg.dpi, facecolor='white')
    plt.close(fig)
    print(f'Saved {output / "behavior_latent_distance_matrix.png"}', flush=True)


if __name__ == '__main__':
    main()
