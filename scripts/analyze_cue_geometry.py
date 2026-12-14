"""Investigate cue-trial UMAP geometry using projection checks and original-space topology."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/cue_geometry.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    sys.path.insert(0, str(Path(cfg.topology_dependency_path)))
    from src.experiments.forecasting.cue_geometry import run
    run(cfg)


if __name__ == '__main__':
    main()
