"""Rank neuron heatmaps by reconstruction minus GLM trial-modulation correlation."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_glm_reconstruction_benchmark.yaml')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.glm_modulation_gallery import run
    run(OmegaConf.load(args.config), args.workers)
