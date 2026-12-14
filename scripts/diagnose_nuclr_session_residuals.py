"""Remove session offsets from cached nuCLR embeddings and evaluate the result."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous_diagnostic', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '4'
    from src.embeddings.session_residual_diagnostic import run
    run(args.previous_diagnostic, args.output)
