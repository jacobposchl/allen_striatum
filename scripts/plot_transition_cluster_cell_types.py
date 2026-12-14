"""Plot cell-type or anatomical composition of saved transition-sequence clusters."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.peak_timing_transition_plot import plot_cell_type_composition, plot_region_composition

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials/transition_sequences')
    parser.add_argument('--region', action='store_true', help='Show CP/ACB instead of D1/D2')
    args = parser.parse_args()
    if args.region:
        plot_region_composition(args.source)
    else:
        plot_cell_type_composition(args.source)
