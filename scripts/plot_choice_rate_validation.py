"""Plot saved OLS trial-fold composition and summarize time sensitivity."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.io import require_compute, resolve
from src.experiments.tuning.choice_rate_validation import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results/experiments/choice_rate_ols')
    args = parser.parse_args()
    require_compute()
    run(resolve(args.results))
