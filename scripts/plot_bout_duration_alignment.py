"""Compare onset/offset alignment across bout-duration thirds."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import resolve
from src.experiments.tuning.bout_duration_alignment import run, plot_duration_distributions

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_duration_alignment.yaml')
    parser.add_argument('--distributions-only', action='store_true',
                        help='Plot the saved bout-duration distributions and grouping cutoffs.')
    args = parser.parse_args()
    cfg = OmegaConf.load(resolve(args.config))
    if args.distributions_only:
        plot_duration_distributions(cfg)
    else:
        run(cfg)
