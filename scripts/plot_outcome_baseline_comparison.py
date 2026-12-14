"""Recompute pre-cue baselines and make a four-panel outcome/RPE comparison."""
import argparse
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/reward_response_heterogeneity')
    parser.add_argument('--baseline-seconds', type=float, default=2.0)
    parser.add_argument('--window', default='0_1s')
    parser.add_argument('--bootstrap-repeats', type=int, default=1000)
    parser.add_argument('--block-trials', type=int, default=20)
    args = parser.parse_args()
    from src.experiments.tuning.outcome_baseline_comparison import run
    run(args.source, args.baseline_seconds, args.window, args.bootstrap_repeats, args.block_trials)
