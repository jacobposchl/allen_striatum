"""Subtract a shared precue baseline from each unit's condition PSTHs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from src.experiments.responses.baseline_relative_go_cue_psth import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='src/configs/baseline_relative_go_cue_psth.yaml')
    args = parser.parse_args()
    run(OmegaConf.load(args.config))
