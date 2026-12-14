"""Encode consecutive one-second population states and color by time since cue."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dynamic_time_since_cue.yaml')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.forecasting.dynamic_time_since_cue import run
    run(cfg)


if __name__ == '__main__':
    main()
