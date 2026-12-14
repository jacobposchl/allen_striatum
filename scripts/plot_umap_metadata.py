"""Color an existing pooled UMAP by firing rate, session, animal, and cell type."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.embeddings.metadata_plot import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/umap_metadata.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
