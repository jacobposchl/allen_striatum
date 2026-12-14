"""Plot anatomical and genetic composition of the population timing-shift groups."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.bout_transition_composition import run

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials/left_reward_offset_transition_trial_63')
    run(parser.parse_args().source)
