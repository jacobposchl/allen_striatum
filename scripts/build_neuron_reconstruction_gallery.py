"""Build a ranked gallery of five-trial observed and predicted neuron responses."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/neuron_reconstruction_gallery.yaml')
    parser.add_argument('--html-only', action='store_true')
    args = parser.parse_args()
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from src.experiments.reconstruction.neuron_response_gallery import build_gallery
    from src.experiments.reconstruction.neuron_response_gallery_html import write_gallery
    if not args.html_only:
        build_gallery(cfg)
    write_gallery(cfg)


if __name__ == '__main__':
    main()
