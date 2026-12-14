"""Plot December 10 latent UMAPs with task metadata and response-family overlays."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/dec10_family_latent_umaps.yaml')
    parser.add_argument('--joint-pca-only', action='store_true', help='Add joint PCA views to the existing figure gallery')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.family_latent_umaps import run, add_joint_pca
    cfg = OmegaConf.load(args.config)
    if not args.joint_pca_only:
        run(cfg)
    add_joint_pca(cfg)
