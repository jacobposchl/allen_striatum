"""Run a frozen-DUNL, hybrid trial-matched neuron contrastive pilot."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_hybrid_contrastive.yaml')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from threadpoolctl import threadpool_limits
    from src.experiments.responses.dunl_contrastive_data import prepare
    with threadpool_limits(limits=cfg.cpu_threads):
        sessions, units = prepare(cfg)
        if args.evaluate_only:
            from src.experiments.responses.dunl_contrastive_train import evaluate_saved
            evaluate_saved(cfg, sessions, units)
        elif not args.prepare_only:
            from src.experiments.responses.dunl_contrastive_train import run
            run(cfg, sessions, units)
