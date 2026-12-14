"""Plot session-by-PC cumulative variance from saved annotated-trial PCA fits."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.tuning.session_population_pca import plot_cumulative_variance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results/experiments/session_population_pca_trial_bounds')
    args = parser.parse_args()
    print(plot_cumulative_variance(args.results))
