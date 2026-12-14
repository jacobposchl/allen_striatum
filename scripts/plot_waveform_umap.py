"""Fit a neuron UMAP from six waveform features, including untagged units."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.embeddings.waveform_umap import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/waveform_umap.yaml')
    parser.add_argument('--metadata-only', action='store_true',
                        help='Color the saved UMAP by CCF positions and firing rates without refitting.')
    args = parser.parse_args()
    if args.metadata_only:
        from src.embeddings.waveform_umap_metadata import run
    run(OmegaConf.load(args.config))
