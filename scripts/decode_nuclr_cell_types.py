"""Decode tagged D1/D2 neurons using residual nuCLR and waveform features."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('components', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--permutations', type=int, default=99)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '1'
    from src.embeddings.cell_type_probe import run
    run(args.components, args.output, args.permutations, args.jobs)
