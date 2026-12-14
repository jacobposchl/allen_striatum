"""Benchmark behavioral and population GLMs on the reconstruction model's hidden bins."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_glm_reconstruction_benchmark.yaml')
    parser.add_argument('--plots-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    if args.plots_only:
        from src.experiments.reconstruction.glm_benchmark_plots import plot_results
        plot_results(cfg)
    else:
        from src.experiments.reconstruction.glm_benchmark import run
        run(cfg)
