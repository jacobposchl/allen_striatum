"""Serve the fitted joint-latent UMAP and response explorer locally."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/joint_latent_explorer.yaml')
    parser.add_argument('--port', type=int, default=8061)
    args = parser.parse_args()
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ[name] = '2'
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.joint_latent_explorer import serve
    serve(OmegaConf.load(args.config), args.port)
