"""Inspect activity and recording quality of neurons with high transport distances."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/experiments/neuron_tuning_profile/745502_2024-12-10/task_window_transport_euclidean')
    args = parser.parse_args()
    for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[variable] = '4'
    from threadpoolctl import threadpool_limits
    from src.experiments.tuning.neuron_transport_outliers import run
    with threadpool_limits(limits=4):
        run(args.source)
