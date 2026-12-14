"""Plot CCF locations of action- and outcome-associated units."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.tuning.action_outcome_anatomy import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/experiments/value_outcome_learning_sua_mua_drift_filtered'))
    run(parser.parse_args().output)
