"""Color December 10 neuron–trial embeddings by current, past, and future task features."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/bout_embedding_task_colors.yaml')
    parser.add_argument('--outcome-only', action='store_true', help='Draw a larger standalone current-outcome UMAP.')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.tuning.bout_embedding_task_colors import run
    run(cfg, outcome_only=args.outcome_only)
