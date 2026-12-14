"""Plot December 10 neuron–trial embeddings with rate filtering and six metadata views."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_trial_overview.yaml')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)

    from src.experiments.tuning.nuclr_trial_overview import run

    run(cfg)
