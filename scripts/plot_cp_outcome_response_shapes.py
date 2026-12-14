"""Plot observed reward and omission responses for tagged CP D1/D2 neurons."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from src.experiments.reconstruction.cp_outcome_response_shapes import run, run_unscaled

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(
        'results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--unscaled', action='store_true',
                        help='Plot tagged and previously classified untagged groups in baseline-relative Hz.')
    args = parser.parse_args()
    (run_unscaled if args.unscaled else run)(args.source, args.seed, args.bootstrap_samples)
