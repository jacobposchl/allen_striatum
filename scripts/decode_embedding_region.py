"""Decode CP versus ACB from trial-level neuron embeddings with held-out neurons."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits
    from src.experiments.tuning.embedding_region_knn import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/embedding_region_knn.yaml')
    parser.add_argument('overrides', nargs='*', help='Configuration overrides as key=value')
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    with threadpool_limits(limits=cfg.cpu_threads):
        run(cfg)
