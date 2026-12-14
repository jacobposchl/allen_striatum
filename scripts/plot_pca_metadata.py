"""Plot pooled embedding PCA colored by firing rate, session, animal, and cell type."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.embeddings.metadata_plot import run, plot_pca_regions
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/pca_metadata.yaml')
    parser.add_argument('--regions-only', action='store_true', help='Color saved PCA coordinates by recorded brain region')
    args = parser.parse_args()
    (plot_pca_regions if args.regions_only else run)(OmegaConf.load(args.config))
