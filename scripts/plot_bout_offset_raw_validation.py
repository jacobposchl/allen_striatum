"""Visualize bout-offset detection against the recorded lick-contact timestamps."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.bout_offset_raw_validation import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', default='745502/2024-12-10_12-06-14/experiment1_recording1')
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials')
    parser.add_argument('--minutes', type=float, nargs=2, default=(30., 40.))
    args = parser.parse_args()
    if args.minutes[0] >= args.minutes[1]:
        parser.error('Minutes must be an increasing interval.')
    run(args.recording, args.source, args.minutes)
