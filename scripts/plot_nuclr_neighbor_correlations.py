"""Color nuCLR UMAP by temporal correlation with latent-space nearest neighbors."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/nuclr_neighbor_correlations.yaml')
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = '4'
    from omegaconf import OmegaConf
    from src.embeddings.neighbor_temporal_correlations import run
    run(OmegaConf.load(args.config))
