"""Reorder saved cosine/Euclidean transport matrices by region and cell type."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/task_window_transport_euclidean')
    args = parser.parse_args()
    from src.experiments.tuning.neuron_transport_order import run
    run(args.source)
