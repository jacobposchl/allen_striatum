"""Prepare a session and draw pooled onset/offset averaging comparisons."""
import argparse
from pathlib import Path
import sys

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.session_peak_timing import prepare
from src.experiments.tuning.green_peak_timing import run_average_comparison

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    source = prepare(cfg)
    for event in ['onset', 'offset']:
        run_average_comparison(source, list(cfg.windows), minute_range=cfg.minutes,
                               pool_outcomes=True, event=event)
