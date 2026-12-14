"""Plot Markov-style timing-state transition probabilities for the original neuron groups."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.transition_markov import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials/transition_sequences')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    run(args.source, args.output)
