"""Fit and display six UMAP coordinates for saved original nuCLR neuron means."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Original nuCLR identity_analysis folder')
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '4'
    from src.embeddings.identity_umap_six_dimensions import run
    run(args.folder)
