"""Plot omission versus reward firing rates separately for ipsi and contra trials."""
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
    parser.add_argument('--window', default='0_1s')
    parser.add_argument('--rpe-sign', action='store_true', help='Compare strictly positive and negative fitted RPE trials')
    args = parser.parse_args()
    from src.experiments.tuning.reward_response_plots import plot_reward_omission_rates
    plot_reward_omission_rates(args.source, args.window, args.rpe_sign)
