"""Plot pooled and per-recording neuron embeddings colored by recorded anatomy."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == '__main__':
    from omegaconf import OmegaConf
    from src.embeddings.recording_regions import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/recording_regions.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
