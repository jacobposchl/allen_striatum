"""Compare condition-specific firing rates with each unit's session mean."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.condition_rate_changes import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/experiments/value_outcome_learning_sua_mua_drift_filtered'))
    parser.add_argument('--all-units', action='store_true',
                        help='Include every encoding-tested unit, regardless of association significance.')
    args = parser.parse_args()
    run(args.output, all_units=args.all_units)
