"""Plot neuron outcome-contrast UMAP by anatomy, cell type, and firing rate."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/outcome_contrast_umap.yaml')
    parser.add_argument('--cp-directions', action='store_true', help='Plot six-dimensional CP UMAPs, with all neurons and tagged neurons only.')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.outcome_contrast_umap import run
    run(OmegaConf.load(args.config), cp_directions=args.cp_directions)
