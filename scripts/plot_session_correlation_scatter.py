"""Color a session's action-rate scatter by correlation to a reference unit."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.unit_spike_correlations import plot_session_scatter


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/experiments/value_outcome_learning_sua_mua_drift_filtered'))
    parser.add_argument('--global-unit-id', required=True)
    args = parser.parse_args()
    plot_session_scatter(args.output, args.global_unit_id)
