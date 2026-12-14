"""Plot population firing-peak latency around actual lick-bout onset and offset."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omegaconf import OmegaConf
from src.data.io import require_compute, resolve
from src.experiments.tuning.bout_event_peak_timing import run, plot_row_zscores, plot_ordered_peak_times


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_event_peak_timing.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dorsoventral-order', action='store_true',
                      help='Plot cached offset peak times ordered from dorsal to ventral by CCF coordinate')
    mode.add_argument('--variance-order', action='store_true', help='Rank cached raw peak times by timing variance')
    mode.add_argument('--row-zscore', action='store_true',
                        help='Plot cached peak times with initial-peak ordering and row z-scores')
    args = parser.parse_args()
    require_compute()
    cfg = OmegaConf.load(resolve(args.config))
    if args.dorsoventral_order:
        plot_ordered_peak_times(cfg, ordering='dorsoventral')
    elif args.variance_order:
        plot_ordered_peak_times(cfg)
    elif args.row_zscore:
        plot_row_zscores(cfg)
    else:
        run(cfg)
