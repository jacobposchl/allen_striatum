"""Measure rate, session geometry, and neuron matching after rate residualization."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original_analysis', type=Path)
    parser.add_argument('matched_analysis', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '4'
    from src.embeddings.rate_residual_diagnostic import run
    run(args.original_analysis, args.matched_analysis, args.output)
