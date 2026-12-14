"""Compare KMeans cluster counts and HDBSCAN on the December 10 repulsion model."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/repulsion_cluster_sweep.yaml')
    parser.add_argument('--stage', choices=['prepare', 'kmeans', 'hdbscan', 'hdbscan-controls', 'report', 'all'], default='all')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(cfg.worker_threads)
    from src.experiments.reconstruction.latent_cluster_sweep import prepare, kmeans_sweep, hdbscan_sweep, hdbscan_controls
    from src.experiments.reconstruction.latent_cluster_sweep_plots import report
    stages = {'prepare': prepare, 'kmeans': kmeans_sweep, 'hdbscan': hdbscan_sweep,
              'hdbscan-controls': hdbscan_controls, 'report': report}
    for name, function in stages.items():
        if args.stage in ('all', name):
            function(cfg)


if __name__ == '__main__':
    main()
