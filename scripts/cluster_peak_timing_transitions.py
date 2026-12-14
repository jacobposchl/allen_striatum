"""Cluster neurons by consecutive-trial transitions in lick-bout peak timing."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.peak_timing_transitions import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='src/configs/peak_timing_transitions.yaml')
    args = parser.parse_args()
    run(args.config)
