"""Combine pooled trial UMAP/PCA with coronal and sagittal neuron positions."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.experiments.forecasting.pooled_latents_anatomy import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pooled_latents_anatomy.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
