"""Continue DUNL contrastive training with resumable checkpoints and Ward matrices."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dunl_contrastive_continue.yaml')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    overrides = OmegaConf.load(args.config)
    base = OmegaConf.load(overrides.base_config)
    cfg = OmegaConf.merge(base, overrides)
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from threadpoolctl import threadpool_limits
    from src.experiments.responses.dunl_contrastive_data import prepare
    from src.experiments.responses.dunl_contrastive_continue import run
    with threadpool_limits(limits=cfg.cpu_threads):
        if args.plot_only:
            from src.data.io import resolve
            from src.experiments.responses.dunl_contrastive_similarity import plot_results
            plot_results(OmegaConf.load(resolve(cfg.output)/'config.yaml'))
        else:
            sessions, units = prepare(cfg)
            run(cfg, sessions, units)
