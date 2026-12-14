"""Regress log firing rate from neuron embeddings and plot cell-type UMAP."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis_folder', type=Path)
    parser.add_argument('--annotations-only', action='store_true', help='Recolor the saved residual UMAP without refitting')
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '4'
    from src.embeddings.rate_residual_umap import plot_annotations, run
    if not args.annotations_only:
        run(args.analysis_folder)
    plot_annotations(args.analysis_folder)
