"""Compare original and anchor-weighted NuCLR trial UMAPs colored by firing rate."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source', required=True, help='Original cue_trial_umap/dec10 directory')
    parser.add_argument('--weighted-checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '4'
    from src.experiments.tuning.anchor_weighting_umap import run
    run(args.baseline_source, args.weighted_checkpoint, args.output, args.device)
