"""Evaluate a completed anchor-weighted NuCLR pilot against the original model."""
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weighted-run', required=True)
    parser.add_argument('--baseline-run', default='results/experiments/nuclr_3p5s_pilot/2026-10-27/165245_698434/contrastive_only_10epochs')
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = '4'
    from src.experiments.tuning.anchor_weighting_comparison import run
    run(args.baseline_run, args.weighted_run)
