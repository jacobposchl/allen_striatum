"""Test continuous response-shape axes against cluster-average templates."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.bout_response_gradients import run, plot_label_distributions, plot_axis_profiles


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_response_gradients.yaml')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--axis-profiles', type=int, choices=[1, 2, 3],
                       help='Plot response shapes along one saved joint axis without refitting.')
    modes.add_argument('--labels-only', action='store_true',
                        help='Plot CP/ACB and D1/D2 distributions on saved joint axes without refitting.')
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    if args.axis_profiles is not None:
        plot_axis_profiles(cfg, args.axis_profiles)
    else:
        (plot_label_distributions if args.labels_only else run)(cfg)
