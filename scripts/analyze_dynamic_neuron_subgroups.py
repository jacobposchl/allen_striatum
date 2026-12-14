"""Discover neuron subgroups in training states and test their recurrence on held-out trials."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dynamic_neuron_subgroups.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.forecasting.dynamic_neuron_subgroups import run
    run(cfg)


if __name__ == '__main__':
    main()
