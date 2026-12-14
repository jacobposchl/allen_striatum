"""Show a selected unit's trial firing rates split by left/right choice."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.single_unit_choice_heatmap import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/experiments/value_outcome_learning_sua_mua_drift_filtered'))
    parser.add_argument('--global-unit-id', required=True)
    args = parser.parse_args()
    run(args.output, args.global_unit_id)
