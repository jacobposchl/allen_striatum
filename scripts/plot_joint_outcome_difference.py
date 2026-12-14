"""Plot per-neuron reward-minus-omission joint latent vectors."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--projection', choices=['umap', 'pca', 'regional-umap', 'rate-filtered-umap'], default='umap')
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = '4'
    from src.experiments.reconstruction.joint_outcome_difference import run, run_pca, run_regions, run_rate_filtered
    if args.projection == 'pca':
        run_pca(args.source)
    elif args.projection == 'regional-umap':
        run_regions(args.source)
    elif args.projection == 'rate-filtered-umap':
        run_rate_filtered(args.source)
    else:
        run(args.source)
