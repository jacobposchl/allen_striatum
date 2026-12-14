"""Plot chronological trial similarity beside a neuron's bout-aligned activity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs')
    parser.add_argument('--unit', type=int, default=132)
    args = parser.parse_args()
    from src.experiments.reconstruction.neuron_similarity_activity import run
    run(Path(args.source), args.unit)
