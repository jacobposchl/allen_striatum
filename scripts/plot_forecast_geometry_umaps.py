"""Redo continuous-session and pooled/per-session trial UMAPs for the new forecast run."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/forecast_geometry_umaps.yaml')
    parser.add_argument('--mode', choices=['trials', 'continuous', 'all'], default='all')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.forecasting.geometry_umaps import run_continuous, run_trials
    if args.mode in ['trials', 'all']:
        run_trials(cfg)
    if args.mode in ['continuous', 'all']:
        run_continuous(cfg)


if __name__ == '__main__':
    main()
