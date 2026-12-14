"""Fit CP and ACB readouts and predict unknown regions from pooled embeddings."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/region_classifier.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    from threadpoolctl import threadpool_limits
    from src.embeddings.region_classifier import run
    with threadpool_limits(limits=cfg.cpu_threads):
        run(cfg)
