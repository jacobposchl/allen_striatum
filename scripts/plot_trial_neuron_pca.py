"""Plot trial-level learned neuron PCA with the saved embedding cluster colors."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    cfg = OmegaConf.load('src/configs/trial_embedding_clusters.yaml')
    for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = str(cfg.cpu_threads)
    from src.experiments.tuning.trial_embedding_clusters import plot_pca
    plot_pca(cfg)
