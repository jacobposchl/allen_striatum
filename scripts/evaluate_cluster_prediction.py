"""Evaluate stability and held-out spike prediction for repulsion-model clusters."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/repulsion_cluster_prediction.yaml')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.cluster_prediction import run
    from src.experiments.reconstruction.cluster_prediction_plots import report
    if not args.report_only:
        run(cfg)
    report(cfg)


if __name__ == '__main__':
    main()
