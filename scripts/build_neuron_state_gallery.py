"""Estimate within-neuron states and build a standalone interactive gallery."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_state_gallery.yaml')
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    from src.experiments.reconstruction.neuron_states import run, run_preview
    cfg = OmegaConf.load(args.config)
    if not args.preview_only and cfg.get('metric', 'cosine') != 'cosine':
        parser.error('Euclidean distance currently supports --preview-only.')
    if not args.preview_only and cfg.get('latent_neighbors', 0):
        parser.error('Nearest-neighbor averaging currently supports --preview-only.')
    (run_preview if args.preview_only else run)(cfg)
