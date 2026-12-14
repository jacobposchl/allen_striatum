"""Show cached spectral assignments in the four-subpanel condition layout."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/condition_state_comparison.yaml')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.condition_state_comparison_plots import spectral_preview
    spectral_preview(OmegaConf.load(args.config))
