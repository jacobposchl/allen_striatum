"""Plot population PSTHs before and during the left-reward offset timing shift."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.io import require_compute
from src.experiments.tuning.bout_transition_psth import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_event_peak_timing_5trials.yaml')
    args=parser.parse_args()
    require_compute()
    run(args.config)
