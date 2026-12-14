"""Show between-unit variation and compare choice-aligned response shapes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/lick_timing_clusters')
    parser.add_argument('--minimum-modulation-hz', type=float, default=1.)
    args = parser.parse_args()
    from src.experiments.tuning.lick_cluster_shapes import run
    run(Path(args.source), args.minimum_modulation_hz)


if __name__ == '__main__':
    main()
