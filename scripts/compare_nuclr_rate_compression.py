"""Compare original nuCLR with a rate-compression or rate-matched-negative run."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='Original identity_analysis directory')
    parser.add_argument('compressed', type=Path, help='Candidate identity_analysis directory (intervention detected from provenance)')
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '4'
    from src.embeddings.rate_compression_comparison import run
    run(args.baseline, args.compressed)
