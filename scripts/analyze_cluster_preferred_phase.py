"""Find trials where clusters concurrently occupy their preferred peak-timing phases."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.cluster_preferred_phase import run
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/experiments/neuron_tuning_profile/745502_2024-12-10/bout_event_peak_timing/rolling_5trials')
    run(parser.parse_args().source)
