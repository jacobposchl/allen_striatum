"""Plot existing value/outcome positives by region and recorded cell label."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.tuning.value_learning_groups import plot_groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('results/experiments/value_outcome_learning'))
    plot_groups(parser.parse_args().output)
