"""Explore waveform/spiking axes and candidate groups without fitting to cell labels."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.tuning.waveform_spiking_pca import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/waveform_spiking_pca.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
