"""Plot population bout peak timing across all chronological trials."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.pooled_bout_peak_timing import run, run_by_outcome, plot_outcome_zoom

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pooled_bout_peak_timing.yaml')
    parser.add_argument('--by-outcome', action='store_true', help='Plot separate rewarded and omission offset heatmaps')
    parser.add_argument('--zoom-minutes', nargs=2, type=float, help='Zoom full-population outcome heatmaps to a recording-minute interval')
    parser.add_argument('--rolling-trials', type=int, help='Outcome averaging window (edges require at least half the trials)')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if args.rolling_trials is not None:
        if args.rolling_trials < 1 or not args.by_outcome or args.zoom_minutes is not None:
            parser.error('--rolling-trials requires a positive value and --by-outcome without --zoom-minutes')
        cfg.rolling_trials = args.rolling_trials
        cfg.minimum_trials = (args.rolling_trials + 1) // 2
    if args.zoom_minutes is not None:
        plot_outcome_zoom(cfg, args.zoom_minutes)
    else:
        (run_by_outcome if args.by_outcome else run)(cfg)
