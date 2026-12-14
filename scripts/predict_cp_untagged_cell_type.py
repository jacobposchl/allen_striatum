"""Fit the tagged-CP outcome probe and plot untagged neurons by predicted type."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from src.experiments.reconstruction.cp_untagged_cell_type import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(
        'results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs'))
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    args = parser.parse_args()
    run(args.source, args.bootstrap_samples)
