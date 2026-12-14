"""Compare trial-event GLMs with speed and slow time effects on saved held-out splits."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/experiments/tuning/configs/trial_event_covariates.yaml')
    args = parser.parse_args()
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = '1'
    from omegaconf import OmegaConf
    from src.data.io import resolve
    from src.experiments.tuning.trial_event_covariates import run
    run(OmegaConf.load(resolve(args.config)))


if __name__ == '__main__':
    main()
