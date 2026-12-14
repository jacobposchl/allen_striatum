"""Show tagged CP outcome-contrast UMAP and saved held-out probe predictions."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from src.experiments.reconstruction.cp_tagged_outcome_decoding import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(
        'results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--neighbors', type=int, default=15)
    parser.add_argument('--min-dist', type=float, default=.15)
    args = parser.parse_args()
    run(args.source, args.seed, args.neighbors, args.min_dist)
