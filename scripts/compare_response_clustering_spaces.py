"""Compare response-family discovery in observed, reconstructed, and joint spaces."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_clustering_space_comparison.yaml')
    parser.add_argument('--plots-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.cpu_threads)
    if args.plots_only:
        from src.experiments.reconstruction.clustering_space_plots import plot_results
        plot_results(cfg)
    else:
        from src.experiments.reconstruction.clustering_space_comparison import run
        run(cfg)
