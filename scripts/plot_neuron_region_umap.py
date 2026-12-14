"""Pool trial embeddings into one point per neuron and color UMAP by region."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_region_umap.yaml')
    parser.add_argument('overrides', nargs='*', help='Configuration overrides as key=value')
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from threadpoolctl import threadpool_limits
    from src.experiments.tuning.neuron_region_umap import run

    with threadpool_limits(limits=cfg.cpu_threads):
        run(cfg)
