"""Quantify a selected population shift in bout-offset peak timing."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import require_compute
from src.experiments.tuning.bout_peak_transition import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_event_peak_timing_5trials.yaml')
    parser.add_argument('--condition', default='left_reward')
    parser.add_argument('--center', type=int, default=63)
    parser.add_argument('--threshold', type=float, default=.2)
    args = parser.parse_args()
    require_compute()
    run(args.config, args.condition, args.center, args.threshold)
