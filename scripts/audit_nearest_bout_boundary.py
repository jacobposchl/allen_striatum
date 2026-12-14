"""Audit actual bout durations and assign each spike to the nearest boundary."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.nearest_bout_boundary import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    run(args.source, args.output)
