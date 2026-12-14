"""Plot condition rows and held-out trials for the December 10 comparison."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/trial_reconstruction/dec10_learned_static_distributed_validation_100epochs')
    parser.add_argument('--output')
    args = parser.parse_args()
    from src.experiments.reconstruction.trial_split_plot import plot_trial_split
    output = args.output or str(Path(args.source)/'glm_reconstruction_benchmark/trial_condition_split.png')
    plot_trial_split(args.source, output)
