"""Measure same-neuron and same-trial enrichment among all joint-space neighbors."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs')
    parser.add_argument('--neighbors', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2048)
    args = parser.parse_args()
    from src.experiments.reconstruction.joint_neighbor_identity import run
    run(Path(args.source), args.neighbors, args.batch_size)
