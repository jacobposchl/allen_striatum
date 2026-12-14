"""Add future-outcome decoding, confusion plots, and family task associations."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/response_family_decoding.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.reconstruction.response_family_decoding import run
    run(cfg, target_names=['next_outcome'])
    from src.experiments.reconstruction.response_family_task_associations import analyze
    analyze(cfg)


if __name__ == '__main__':
    main()
